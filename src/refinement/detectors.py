"""Pluggable hallucination detectors for the refinement loop.

Each detector consumes the rendered views of the current iteration (plus
camera metadata) and emits per-view severities in [0, 1]. Detectors are
independent and individually toggleable, which makes ablation studies
("no VLM", "no Janus check", …) one-line configuration changes.

Detectors
---------
* :class:`ConsistencyDetector`     — angularly-weighted all-pairs appearance
  disagreement (dense-view aware).
* :class:`JanusDetector`           — mirrored opposite-view similarity
  (duplicated-front artifact).
* :class:`DepthAnomalyDetector`    — internal depth-tear density plus
  silhouette fragmentation (floating geometry).
* :class:`ImageReferenceDetector`  — CLIP similarity against the actual input
  photo (the only detector that checks the *target*, not just self-consistency).
* :class:`VLMDetector`             — local LLaVA view inspection (optional,
  slow; subsamples views to bound cost).

Use :func:`fuse_detections` to combine detector outputs into a single
per-view severity map and a global bias.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Tuple

import numpy as np
import trimesh

from view_consistency import (
    angular_consistency_scores,
    depth_edge_scores,
    embed_views,
    janus_scores,
    silhouette_fragment_scores,
    check_view_consistency,
)


@dataclass
class DetectionContext:
    """Everything a detector may need for one loop iteration."""
    mesh: trimesh.Trimesh
    rgb_views: Dict[str, Path]
    depth_views: Dict[str, Path] = field(default_factory=dict)
    silhouette_views: Dict[str, Path] = field(default_factory=dict)
    view_angles: Optional[Dict[str, Tuple[float, float]]] = None
    iteration: int = 0


@dataclass
class DetectionResult:
    name: str
    view_scores: Dict[str, float]
    global_bias: float = 0.0
    notes: List[str] = field(default_factory=list)


class ViewDetector(Protocol):
    """Pluggable detector interface: views in, per-view severities out."""

    name: str

    def detect(self, ctx: DetectionContext) -> DetectionResult: ...


# ---------------------------------------------------------------------------
# Implementations
# ---------------------------------------------------------------------------

@dataclass
class ConsistencyDetector:
    """Angular all-pairs appearance consistency (legacy-pairs fallback)."""

    sigma_deg: float = 35.0
    similarity_threshold: float = 0.85
    embed_size: int = 32
    name: str = "consistency"

    def detect(self, ctx: DetectionContext) -> DetectionResult:
        # Depth embeddings are shading/colour invariant — prefer them.
        source = ctx.depth_views or ctx.rgb_views
        embeddings, _ = embed_views(source, size=self.embed_size)
        if not embeddings and source is not ctx.rgb_views:
            embeddings, _ = embed_views(ctx.rgb_views, size=self.embed_size)
        if ctx.view_angles:
            scores, _ = angular_consistency_scores(
                embeddings, ctx.view_angles,
                sigma_deg=self.sigma_deg,
                similarity_threshold=self.similarity_threshold,
            )
        else:
            result = check_view_consistency(
                ctx.rgb_views, similarity_threshold=self.similarity_threshold
            )
            scores = result.signal_scores.get("consistency", result.view_scores)
        return DetectionResult(name=self.name, view_scores=scores)


@dataclass
class JanusDetector:
    """Mirrored opposite-view similarity — flags duplicated-front artifacts."""

    opposite_tol_deg: float = 30.0
    sim_threshold: float = 0.90
    embed_size: int = 32
    name: str = "janus"

    def detect(self, ctx: DetectionContext) -> DetectionResult:
        if not ctx.view_angles:
            return DetectionResult(name=self.name, view_scores={})
        # Janus duplication is a *shape* symmetry — depth views expose it
        # without interference from per-face colouring.
        source = ctx.depth_views or ctx.rgb_views
        embeddings, flipped = embed_views(source, size=self.embed_size)
        scores = janus_scores(
            embeddings, flipped, ctx.view_angles,
            opposite_tol_deg=self.opposite_tol_deg,
            sim_threshold=self.sim_threshold,
        )
        return DetectionResult(name=self.name, view_scores=scores)


@dataclass
class DepthAnomalyDetector:
    """Depth-tear density + silhouette fragmentation (floating geometry).

    Tear density is median-relative across views (self-occlusion on healthy
    objects is normal; only outlier views are flagged). Silhouette
    fragmentation is absolute — extra islands are always defects.
    """

    grad_threshold: float = 0.20
    density_scale: float = 0.08
    name: str = "depth_anomaly"

    def detect(self, ctx: DetectionContext) -> DetectionResult:
        scores: Dict[str, float] = {}
        if ctx.depth_views:
            scores = depth_edge_scores(
                ctx.depth_views,
                grad_threshold=self.grad_threshold,
                density_scale=self.density_scale,
            )
        if ctx.silhouette_views:
            frag = silhouette_fragment_scores(ctx.silhouette_views)
            for name, sev in frag.items():
                scores[name] = max(scores.get(name, 0.0), sev)
        return DetectionResult(name=self.name, view_scores=scores)


@dataclass
class ImageReferenceDetector:
    """Compares the mesh against the actual input photo via CLIP.

    Every other detector only checks the mesh's *self*-consistency; this is
    the one signal grounded in what the object is actually supposed to look
    like. It renders its own near-frontal view(s) directly from the mesh
    (default: the canonical camera at 0 deg az/el — the angle single-image
    reconstructors condition the mesh's "front" on, see
    ``renderer.CANONICAL_VIEWS``) using the mesh's *real* vertex colors when
    available — deliberately not the shared ``ctx.rgb_views``, which are
    hash-colored per face for shape-only consistency checks and would make
    any CLIP comparison meaningless.

    A whole-image CLIP similarity has no per-vertex locality, so this
    contributes only a ``global_bias`` (uniformly raises correction weight
    everywhere), the same mechanism :class:`VLMDetector` uses for its
    holistic judgement — it does not populate ``view_scores``.

    Caveat: a render sits on a flat background while the photo may not be
    background-removed, and untextured meshes render flat grey — both bias
    raw similarity down *hard*. Measured on a real (photo, reconstructed
    mesh) pair from this pipeline: a correct match scored only ~0.43
    cosine similarity, an unrelated mismatched mesh ~0.39 — the direction is
    right (matched > mismatched) but the margin is small, nowhere near the
    0.9+ CLIP reaches on photorealistic renders. ``sim_threshold=0.5`` below
    is set from that one data point, not a proper calibration sweep — treat
    it as a starting point to retune per generator/render setup, not a
    trustworthy constant.

    Always applies, regardless of mesh size: the differentiable renderer has
    no back-face culling and its cost scales with the full face count
    (~0.5s/1000 faces at ``image_size=128`` on CPU), so above ``max_faces``
    the mesh is cluster-decimated (see ``clip_guidance.decimate_for_render``)
    instead of skipping — nearby vertices are merged so the render still
    shows the whole object's silhouette (unlike randomly dropping faces,
    which can punch holes anywhere on the surface), just at lower detail.
    """

    reference_image: Optional[Path] = None
    #: Near-front views only, deliberately. The photo shows ONE side of the
    #: object, so a CLIP comparison from behind or below is measuring the
    #: similarity of two things that were never supposed to match — and since
    #: the bias below is driven by ``min(sims)``, one back view would pin it at
    #: its maximum every iteration and destroy the signal. Coverage of the
    #: unseen sides is the job of ``silhouette_iou`` (shape, not appearance)
    #: and of the view-based detectors, which already render the full sphere.
    camera_angles: Tuple[Tuple[float, float], ...] = (
        (0.0, 0.0), (-25.0, 0.0), (25.0, 0.0), (0.0, 20.0),
    )
    image_size: int = 128
    sim_threshold: float = 0.5
    max_faces: int = 40_000

    #: Silhouette-IoU term: compare the rendered front alpha against the input
    #: photo's mask. This is the shape-grounded half of the detector — CLIP
    #: embeddings are appearance-dominated and famously tolerant of a wrong
    #: outline, so a mesh can hold a decent CLIP score while its profile does
    #: not match the photo at all.
    use_silhouette_iou: bool = True
    #: IoU at or above this counts as a match (bias 0); at 0 IoU the bias is 1.
    iou_threshold: float = 0.75
    name: str = "image_reference"

    _ref_embedding: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _ref_mask: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _mask_unavailable: bool = field(default=False, init=False, repr=False)
    _unavailable: bool = field(default=False, init=False, repr=False)

    def detect(self, ctx: DetectionContext) -> DetectionResult:
        if self.reference_image is None:
            return DetectionResult(name=self.name, view_scores={})
        if self._unavailable:
            return DetectionResult(name=self.name, view_scores={}, notes=["clip_unavailable"])

        from clip_guidance import decimate_for_render, get_clip_encoder, mesh_vertex_colors, normalize_for_render

        encoder = get_clip_encoder()
        if encoder is None:
            self._unavailable = True
            return DetectionResult(name=self.name, view_scores={}, notes=["clip_unavailable"])

        if self._ref_embedding is None:
            try:
                self._ref_embedding = encoder.encode_image_path(self.reference_image)
            except Exception:
                self._unavailable = True
                return DetectionResult(name=self.name, view_scores={}, notes=["reference_load_failed"])

        if ctx.mesh.vertices.shape[0] == 0:
            return DetectionResult(name=self.name, view_scores={})

        try:
            import torch

            from refinement.diffrender import RenderConfig, render
        except Exception:
            self._unavailable = True
            return DetectionResult(name=self.name, view_scores={}, notes=["clip_unavailable"])

        verts_raw = torch.tensor(ctx.mesh.vertices, dtype=torch.float32)
        colors_full = mesh_vertex_colors(ctx.mesh)
        verts_dec, faces, colors = decimate_for_render(verts_raw, ctx.mesh.faces, self.max_faces, colors=colors_full)
        verts = normalize_for_render(verts_dec)
        cfg = RenderConfig(image_size=self.image_size)

        sims: List[float] = []
        front_alpha = None
        with torch.no_grad():
            for az, el in self.camera_angles:
                try:
                    rgb, alpha = render(verts, faces, az, el, vertex_colors=colors, cfg=cfg)
                    emb = encoder.encode_image(rgb).squeeze(0).numpy()
                except Exception:
                    continue
                # The IoU term is only meaningful from the angle the photo was
                # taken at, i.e. the canonical front the reconstructor
                # conditioned on.
                if front_alpha is None and (az, el) == (0.0, 0.0):
                    front_alpha = np.asarray(alpha.squeeze().cpu().numpy())
                denom = float(np.linalg.norm(emb) * np.linalg.norm(self._ref_embedding))
                sim = float(np.dot(emb, self._ref_embedding) / denom) if denom > 1e-9 else 0.0
                sims.append(sim)

        if not sims:
            return DetectionResult(name=self.name, view_scores={})

        scale = max(1.0 - self.sim_threshold, 1e-6)
        clip_bias = float(np.clip((self.sim_threshold - min(sims)) / scale, 0.0, 1.0))
        notes = [f"clip_sim={min(sims):.3f}"]

        iou_bias = 0.0
        if self.use_silhouette_iou and front_alpha is not None:
            iou = self._silhouette_iou(front_alpha)
            if iou is not None:
                iou_scale = max(self.iou_threshold, 1e-6)
                iou_bias = float(np.clip((self.iou_threshold - iou) / iou_scale, 0.0, 1.0))
                notes.append(f"silhouette_iou={iou:.3f}")
            else:
                notes.append("silhouette_iou=unavailable")

        # Max-fuse, matching how `fuse_detections` combines detectors: either
        # a wrong appearance OR a wrong outline is enough to demand correction,
        # and averaging would let a good CLIP score mask a bad silhouette.
        global_bias = max(clip_bias, iou_bias)
        return DetectionResult(
            name=self.name, view_scores={}, global_bias=global_bias, notes=notes,
        )

    def _silhouette_iou(self, alpha: np.ndarray) -> Optional[float]:
        """IoU between the rendered front silhouette and the photo's mask.

        Both masks are cropped to their tight bounding box and resampled to a
        common size first, so this measures *shape* agreement and not camera
        framing — the render's scale and centring are set by the loop's camera,
        not by however the object happened to sit in the photo, and raw IoU
        would otherwise be dominated by that mismatch.
        """
        ref = self._reference_mask()
        if ref is None:
            return None
        a = self._normalize_mask(np.asarray(alpha) > 0.5)
        b = self._normalize_mask(ref)
        if a is None or b is None:
            return None
        union = float(np.logical_or(a, b).sum())
        if union <= 0.0:
            return None
        return float(np.logical_and(a, b).sum() / union)

    @staticmethod
    def _normalize_mask(mask: np.ndarray, size: int = 128) -> Optional[np.ndarray]:
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        if not rows.any() or not cols.any():
            return None
        r0, r1 = np.where(rows)[0][[0, -1]]
        c0, c1 = np.where(cols)[0][[0, -1]]
        cropped = mask[r0:r1 + 1, c0:c1 + 1]
        from PIL import Image as _Image

        resized = _Image.fromarray((cropped * 255).astype(np.uint8)).resize(
            (size, size), _Image.NEAREST
        )
        return np.asarray(resized) > 127

    def _reference_mask(self) -> Optional[np.ndarray]:
        """Foreground mask of the input photo, cached after the first call.

        Prefers a real alpha channel (the pipeline's background removal writes
        one). Falls back to flood-filling the background from the image border
        by color distance, which handles the plain-backdrop product shots this
        pipeline is usually given but will not survive a cluttered photo — in
        that case the IoU term is better off unavailable than confidently
        wrong, so an all-foreground or all-background result is rejected.
        """
        if self._ref_mask is not None:
            return self._ref_mask
        if self._mask_unavailable or self.reference_image is None:
            return None
        # Shared with ClipGuidedOptimizer's silhouette loss so detection and
        # correction agree on what "the object" is in the photo.
        from clip_guidance import load_foreground_mask

        mask = load_foreground_mask(self.reference_image)
        if mask is None:
            self._mask_unavailable = True
            return None
        self._ref_mask = mask
        return self._ref_mask


@dataclass
class VLMDetector:
    """LLaVA-based view inspection. ``max_views`` bounds the inference cost
    by evenly subsampling the rendered views."""

    detector: object = None      # lmm_detector.LLaVADetector
    max_views: int = 6
    name: str = "vlm"

    def detect(self, ctx: DetectionContext) -> DetectionResult:
        if self.detector is None or not ctx.rgb_views:
            return DetectionResult(name=self.name, view_scores={})

        from lmm_detector import detect_issues

        names = sorted(ctx.rgb_views.keys())
        if self.max_views > 0 and len(names) > self.max_views:
            idx = np.linspace(0, len(names) - 1, self.max_views).astype(int)
            names = [names[i] for i in idx]
        subset = {n: ctx.rgb_views[n] for n in names}

        detection = detect_issues(subset, detector=self.detector)
        return DetectionResult(
            name=self.name,
            view_scores=dict(detection.view_scores),
            global_bias=float(detection.global_bias),
            notes=list(detection.notes),
        )


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

def fuse_detections(
    results: List[DetectionResult],
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, float], float, Dict[str, Dict[str, float]]]:
    """Max-fuse detector outputs into one per-view severity map.

    Returns ``(view_scores, global_bias, per_detector_breakdown)``. A
    detector's contribution can be down-weighted (or muted with 0.0) via
    ``weights[name]``.
    """
    weights = weights or {}
    fused: Dict[str, float] = {}
    breakdown: Dict[str, Dict[str, float]] = {}
    global_bias = 0.0

    for result in results:
        w = float(weights.get(result.name, 1.0))
        breakdown[result.name] = dict(result.view_scores)
        if w <= 0.0:
            continue
        for view, sev in result.view_scores.items():
            contrib = float(np.clip(w * sev, 0.0, 1.0))
            fused[view] = max(fused.get(view, 0.0), contrib)
        global_bias = max(global_bias, float(np.clip(w * result.global_bias, 0.0, 1.0)))

    return fused, global_bias, breakdown
