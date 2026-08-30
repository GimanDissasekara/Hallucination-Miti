"""Image-conditioned guidance via CLIP — the input photo's own signal.

Every existing detector checks the mesh's *self*-consistency (does it look
the same from multiple angles); every existing optimizer regularises toward
the mesh's *own* starting vertices. Neither ever compares against the photo
the mesh was reconstructed from. This module is the shared piece that closes
that gap: one CLIP image encoder, used two ways —

* :class:`~refinement.detectors.ImageReferenceDetector` — embeds the input
  photo once and compares it (non-differentiably) against near-frontal
  rendered views, so a reconstruction that drifted from the photo is
  actually flagged.
* :class:`~refinement.optimizers.ClipGuidedOptimizer` — differentiably
  renders the mesh (via ``refinement.diffrender``) and back-propagates a
  CLIP similarity loss straight to vertex positions, so correction has an
  actual target instead of only a smoothness prior.

Both paths share :meth:`ClipEncoder.encode_image` so a "0.8 similarity" from
the detector and the loss the optimizer descends mean the same thing.

Neither path skips large meshes. The differentiable renderer's cost scales
with the *full* face count (no back-face culling — see
``refinement.diffrender``), so a real TripoSR/Shap-E mesh (50k-500k faces)
is too slow to render whole; above a budget, :func:`decimate_for_render`
merges nearby vertices (voxel-grid clustering) into a lower-detail proxy
that still shows the whole silhouette, rather than either skipping the mesh
or randomly dropping faces (which can punch holes anywhere on the surface,
and leaves whatever vertices weren't picked with zero gradient). The merge
is a differentiable mean, so every original vertex still gets a gradient
share through its cluster.

Caveat: renders sit on a flat white background (matching
``refinement.diffrender.RenderConfig.bg``) while the input photo may not be
background-removed, which biases raw similarity down uniformly. Both
consumers treat the threshold as tunable rather than assuming a fixed
absolute similarity is "correct" — see their docstrings.

Degrades gracefully: if ``transformers``/``torch`` are missing or the model
weights can't be fetched (no internet on first run), :func:`get_clip_encoder`
returns ``None`` and callers skip image-grounding rather than crashing —
the same fallback discipline as ``critic.build_critic``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# OpenAI CLIP's standard preprocessing constants (same values baked into
# `CLIPImageProcessor` for every openai/clip-vit-* checkpoint). Hardcoded so
# the differentiable render path doesn't need a PIL-based processor.
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class ClipEncoder:
    """Frozen CLIP image encoder, usable on both plain tensors and images on
    disk. All CLIP weights are frozen (``requires_grad_(False)``) — gradients
    only ever flow *through* the model into an upstream image tensor, never
    into CLIP itself.
    """

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32") -> None:
        import torch
        from transformers import CLIPModel

        self.torch = torch
        self.model = CLIPModel.from_pretrained(model_name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.image_size = int(self.model.config.vision_config.image_size)
        self._mean = torch.tensor(_CLIP_MEAN).view(1, 3, 1, 1)
        self._std = torch.tensor(_CLIP_STD).view(1, 3, 1, 1)

    def encode_image(self, img_hw3):
        """Embed an ``(H, W, 3)`` float tensor in ``[0, 1]`` — the exact
        layout ``refinement.diffrender.render()`` returns, so this is safe to
        call directly on a differentiable render with gradients flowing back
        to vertex positions. Returns an L2-normalised ``(1, dim)`` tensor.
        """
        torch = self.torch
        x = img_hw3.permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)
        x = torch.nn.functional.interpolate(
            x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
        )
        mean = self._mean.to(device=x.device, dtype=x.dtype)
        std = self._std.to(device=x.device, dtype=x.dtype)
        x = (x - mean) / std
        # Call vision_model + visual_projection directly rather than
        # get_image_features(): in transformers 5.x that method's return_dict
        # path drops the projection head entirely (returns raw encoder output,
        # not the projected embedding) — a version quirk, not a stable API.
        pooled = self.model.vision_model(pixel_values=x).pooler_output
        feats = self.model.visual_projection(pooled)
        return feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def encode_image_path(self, path: Path) -> np.ndarray:
        """Non-differentiable embedding of an image file — for detector use."""
        from PIL import Image

        torch = self.torch
        img = Image.open(path).convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        with torch.no_grad():
            emb = self.encode_image(torch.from_numpy(arr))
        return emb.squeeze(0).cpu().numpy()


def load_foreground_mask(path) -> Optional[np.ndarray]:
    """Binary foreground mask of an input photo, full resolution, or ``None``.

    Shared by :class:`~refinement.detectors.ImageReferenceDetector` (measures a
    silhouette IoU) and :class:`~refinement.optimizers.ClipGuidedOptimizer`
    (descends a differentiable silhouette loss), so both agree on what "the
    object" is in the photo.

    Prefers a real alpha channel (the pipeline's background removal writes one).
    Falls back to flood-filling the background from the image border by colour
    distance, which handles the plain-backdrop product shots this pipeline is
    usually given but will not survive a cluttered photo — in that case an
    all-foreground or all-background result is rejected (returns ``None``) so
    the silhouette signal is dropped rather than being confidently wrong.
    """
    try:
        from PIL import Image
    except Exception:
        return None
    try:
        img = Image.open(path)
    except Exception:
        return None

    if img.mode in ("RGBA", "LA"):
        alpha = np.asarray(img.convert("RGBA"))[..., 3]
        if alpha.min() < 250:                      # a real, used alpha channel
            return alpha > 127

    rgb = np.asarray(img.convert("RGB")).astype(np.float32)
    if rgb.ndim != 3:
        return None
    border = np.concatenate([
        rgb[0].reshape(-1, 3), rgb[-1].reshape(-1, 3),
        rgb[:, 0].reshape(-1, 3), rgb[:, -1].reshape(-1, 3),
    ])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(rgb - bg, axis=-1)
    mask = dist > 40.0
    frac = float(mask.mean())
    if not (0.02 < frac < 0.95):                   # implausible segmentation
        return None
    return mask


def _mask_centroid_radius(mask: np.ndarray):
    """(row, col) centroid and area-equivalent radius of a boolean mask, or
    ``None`` if empty. Radius is ``sqrt(area / pi)`` — the radius of a disc with
    the same area, an aspect-ratio-agnostic size measure used to align two
    silhouettes by size without distorting either one's shape."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    area = float(ys.size)
    return float(ys.mean()), float(xs.mean()), float(np.sqrt(area / np.pi))


def align_mask_to_alpha(mask: np.ndarray, alpha_np: np.ndarray) -> Optional[np.ndarray]:
    """Place a full-resolution photo ``mask`` into the render frame so it sits at
    the same centroid and size as the mesh's rendered silhouette ``alpha_np``.

    Returns an ``(S, S)`` float mask (same size as ``alpha_np``) aligned by an
    isotropic scale + translation only — never an anisotropic bbox stretch — so
    the *shape* difference between the photo outline and the mesh outline
    survives as loss signal while the arbitrary framing difference (a photo
    frames its object differently than the unit-sphere-normalised render) is
    removed. Aligning to the mesh's own silhouette (rather than assuming a fixed
    coverage) also stops the loss from being able to cheat by globally
    translating or rescaling the whole mesh. Returns ``None`` if either
    silhouette is empty.
    """
    from PIL import Image

    src = _mask_centroid_radius(mask > 0)
    dst = _mask_centroid_radius(alpha_np > 0.5)
    if src is None or dst is None:
        return None
    _sy, _sx, r_src = src
    cy, cx, r_dst = dst
    # Output matches the reference array's shape exactly — square (S, S) for the
    # silhouette-loss render, or a non-square voxel footprint (nY, nX) for the
    # visual-hull carve. Area-radius alignment is aspect-ratio-agnostic, so both
    # work without special-casing.
    H, W = int(alpha_np.shape[0]), int(alpha_np.shape[1])

    # Crop the photo mask to its bounding box, isotropically resize so its
    # area-radius matches the render's, then paste centred on the render's
    # centroid.
    ys, xs = np.nonzero(mask > 0)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = (mask[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
    scale = (r_dst / r_src) if r_src > 1e-6 else 1.0
    new_h = max(1, int(round(crop.shape[0] * scale)))
    new_w = max(1, int(round(crop.shape[1] * scale)))
    resized = np.asarray(
        Image.fromarray(crop).resize((new_w, new_h), Image.NEAREST)
    ) > 127

    canvas = np.zeros((H, W), dtype=np.float32)
    top = int(round(cy - new_h / 2.0))
    left = int(round(cx - new_w / 2.0))
    # Intersect the paste rectangle with the canvas (object may extend past it).
    cy0, cy1 = max(0, top), min(H, top + new_h)
    cx0, cx1 = max(0, left), min(W, left + new_w)
    if cy1 <= cy0 or cx1 <= cx0:
        return None
    sy0, sx0 = cy0 - top, cx0 - left
    canvas[cy0:cy1, cx0:cx1] = resized[sy0:sy0 + (cy1 - cy0), sx0:sx0 + (cx1 - cx0)]
    return canvas


def normalize_for_render(verts_t):
    """Center + unit-sphere-scale a vertex tensor, matching
    ``renderer.render_views()``'s convention exactly.

    ``refinement.diffrender.render()`` does *not* normalise internally (it
    assumes whatever frame the caller already renders in) — mesh coordinates
    straight from disk are frequently off-center / not unit-scale, which
    silently renders an empty frame (nothing inside the camera frustum) with
    no error. Centre/scale are computed with gradients detached: correction
    should move vertices *within* a fixed reference frame, not let the
    optimizer shrink/translate the whole object to cheat a better CLIP score.
    """
    centre = verts_t.detach().mean(dim=0, keepdim=True)
    scale = (verts_t.detach() - centre).norm(dim=-1).max().clamp_min(1e-9)
    return (verts_t - centre) / scale


def mesh_vertex_colors(mesh):
    """Real per-vertex RGB in ``[0, 1]`` if the mesh defines one, else
    ``None``.

    ``renderer.py``'s shared rasteriser (used for the other detectors' RGB
    views) deliberately colors each face with an arbitrary hash — it only
    needs *some* deterministic per-view signal for shape/silhouette
    consistency checks, not real appearance. That makes it useless for CLIP
    comparison against a real photo, so the CLIP paths render separately
    (via ``refinement.diffrender``) using the mesh's actual color when
    available. Meshes with no color data (``mesh.visual.kind is None``,
    common for untextured reconstructions) fall back to a flat grey
    albedo — still shape-informative to CLIP, just weaker than real color.
    """
    import numpy as np

    visual = getattr(mesh, "visual", None)
    if visual is None or getattr(visual, "kind", None) is None:
        return None
    try:
        vc = np.asarray(visual.vertex_colors, dtype=np.float32)[:, :3] / 255.0
    except Exception:
        return None
    if vc.shape[0] != mesh.vertices.shape[0]:
        return None
    import torch

    return torch.from_numpy(vc)


def subsample_faces(faces: np.ndarray, max_faces: int, rng=None) -> np.ndarray:
    """Random face subsample, bounding a differentiable render's cost
    regardless of the mesh's real face count.

    Superseded by :func:`decimate_for_render` for actual rendering (random
    dropping is spatially incoherent — it can punch holes anywhere on the
    surface, and any vertex whose faces all got dropped receives *zero*
    gradient that call). Kept as a cheap fallback for callers that don't need
    render-quality coverage.
    """
    n = faces.shape[0]
    if n <= max_faces:
        return faces
    logger.debug("subsample_faces: %d faces -> random %d (%.0f%% kept)", n, max_faces, 100.0 * max_faces / n)
    rng = rng or np.random.default_rng()
    idx = rng.choice(n, size=max_faces, replace=False)
    return faces[idx]


def build_face_clusters(verts_np: np.ndarray, faces: np.ndarray, target_faces: int, max_iter: int = 8):
    """Voxel-grid vertex clustering that reduces a mesh to roughly
    ``target_faces`` triangles, preserving overall shape instead of punching
    random holes in it (see :func:`decimate_for_render`).

    Vertices are binned into a cubic grid over the mesh's bounding box; all
    vertices in one cell collapse to a single cluster. Binary-searches the
    grid resolution so the resulting (post-merge, degenerate-triangle-
    dropped) face count lands close to ``target_faces`` without exceeding
    it. Purely geometric (computed from a plain position array, not a
    tensor) — cheap enough (tens of ms) to redo every call.

    Returns ``(cluster_id, cluster_faces)``: ``cluster_id`` is ``(V,)``,
    mapping each original vertex to a cluster index; ``cluster_faces`` is
    ``(F', 3)`` triangles reindexed onto clusters, with degenerate triangles
    dropped — both the exact case (two-or-more corners landed in the same
    cluster) and near-zero-area "slivers" (three *different* clusters that
    are nonetheless nearly collinear/coincident after collapsing). The
    renderer's soft-rasteriser computes barycentric weights that blow up
    without bound for points just outside a sliver triangle — dropping them
    here is cheap insurance against that (see ``decimate_for_render``
    caveat).
    """
    n_verts = verts_np.shape[0]
    if faces.shape[0] <= target_faces:
        return np.arange(n_verts), faces

    bbox_min = verts_np.min(axis=0)
    bbox_max = verts_np.max(axis=0)
    extent = np.maximum(bbox_max - bbox_min, 1e-9)
    mesh_scale = float(np.linalg.norm(extent))
    # Sliver threshold relative to the *expected* post-decimation triangle
    # size (mesh_scale^2 spread over target_faces triangles), not an
    # absolute fraction of the whole mesh's bounding box: a real mesh with
    # tens of thousands of faces already has individually tiny triangles
    # (e.g. median area ~2e-5 on a bbox-diagonal-1.5 mesh isn't unusual), so
    # measuring "small" against the whole mesh's scale flags *everything* as
    # a sliver. 2% of the expected triangle area only catches genuine
    # degenerate slivers.
    expected_area = (mesh_scale ** 2) / max(target_faces, 1)
    area_floor = (0.02 * expected_area) ** 2  # squared-area threshold (avoids a sqrt per triangle)

    def _cluster_at(res: int):
        voxel = extent / res
        coords = np.floor((verts_np - bbox_min) / voxel).astype(np.int64)
        coords = np.clip(coords, 0, res - 1)
        keys = (coords[:, 0] * res + coords[:, 1]) * res + coords[:, 2]
        _, cluster_id = np.unique(keys, return_inverse=True)
        n_clusters = int(cluster_id.max()) + 1

        # Cluster centroids in plain numpy — only to size-filter triangles
        # below; the real (differentiable) positions come from cluster_pool()
        # later, so this copy never touches the autograd graph.
        sums = np.zeros((n_clusters, 3), dtype=np.float64)
        counts = np.zeros((n_clusters,), dtype=np.float64)
        np.add.at(sums, cluster_id, verts_np)
        np.add.at(counts, cluster_id, 1.0)
        centroids = sums / np.maximum(counts, 1.0)[:, None]

        cf = cluster_id[faces]
        degenerate = (cf[:, 0] == cf[:, 1]) | (cf[:, 1] == cf[:, 2]) | (cf[:, 0] == cf[:, 2])
        cf_nondeg = cf[~degenerate]

        v0, v1, v2 = centroids[cf_nondeg[:, 0]], centroids[cf_nondeg[:, 1]], centroids[cf_nondeg[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        area2 = np.einsum("ij,ij->i", cross, cross)  # (2*area)^2, monotonic in area — no sqrt needed
        cf_filtered = cf_nondeg[area2 > 4.0 * area_floor]

        # Safety net: never return zero faces. If the area filter (which is
        # only an approximation) happens to wipe out everything at this
        # resolution, fall back to the degenerate-only filtered set rather
        # than handing the caller an unrenderable empty mesh.
        return cluster_id, (cf_filtered if cf_filtered.shape[0] > 0 else cf_nondeg)

    # Binary search for the largest grid resolution whose resulting face
    # count still fits under target_faces (finer grid = more clusters = more
    # faces survive = closer to the original mesh, so we push resolution up
    # as far as the budget allows).
    lo, hi = 2, 512
    best_id, best_faces = _cluster_at(lo)
    for _ in range(max_iter):
        if hi - lo <= 1:
            break
        mid = (lo + hi) // 2
        cid, cf = _cluster_at(mid)
        if cf.shape[0] <= target_faces:
            lo = mid
            best_id, best_faces = cid, cf
        else:
            hi = mid
    if best_faces.shape[0] == 0:
        # Should be unreachable given the inner fallback, but a mesh that
        # can't be decimated at all is safer rendered whole (slow) than not
        # rendered (silently wrong/blank).
        return np.arange(n_verts), faces
    return best_id, best_faces


def cluster_pool(values, cluster_id: np.ndarray):
    """Mean-pool an ``(N, C)`` tensor into ``(num_clusters, C)`` by
    ``cluster_id`` (as built by :func:`build_face_clusters`).

    Differentiable when ``values`` requires grad — ``index_add_`` has a
    defined backward, so gradients on the pooled output split evenly back to
    every member of each cluster. This is the whole point relative to random
    face subsampling: no vertex is ever left with zero gradient just because
    it wasn't picked — everything contributes, just averaged with its
    spatial neighbours.
    """
    import torch

    device = values.device
    cluster_id_t = torch.from_numpy(cluster_id).to(device=device, dtype=torch.long)
    n_clusters = int(cluster_id.max()) + 1
    sums = torch.zeros((n_clusters, values.shape[1]), device=device, dtype=values.dtype)
    counts = torch.zeros((n_clusters, 1), device=device, dtype=values.dtype)
    sums.index_add_(0, cluster_id_t, values)
    counts.index_add_(0, cluster_id_t, torch.ones((values.shape[0], 1), device=device, dtype=values.dtype))
    return sums / counts.clamp_min(1.0)


def decimate_for_render(verts_t, faces: np.ndarray, max_faces: int, colors=None):
    """One-call helper: cluster-decimate a mesh for a cost-bounded
    differentiable render.

    Returns ``(verts_decimated, faces_decimated_tensor, colors_decimated)``.
    Below ``max_faces`` this is the identity (just tensor-ifies ``faces``,
    no decimation). Vertex clustering is computed from a detached snapshot
    of ``verts_t`` (geometry only needs to be *approximately* current, and
    this avoids differentiating through the clustering decision itself,
    which is a discrete/non-differentiable assignment anyway); the actual
    position averaging (:func:`cluster_pool`) is fully differentiable, so
    gradients reach every original vertex, not just a lucky random subset.
    """
    import torch

    if faces.shape[0] <= max_faces:
        return verts_t, torch.from_numpy(faces.astype(np.int64)).to(verts_t.device), colors

    verts_np = verts_t.detach().cpu().numpy()
    cluster_id, cluster_faces = build_face_clusters(verts_np, faces, max_faces)
    logger.debug(
        "decimate_for_render: %d faces -> %d clustered faces (%.0f%% of budget)",
        faces.shape[0], cluster_faces.shape[0], 100.0 * cluster_faces.shape[0] / max(max_faces, 1),
    )
    verts_dec = cluster_pool(verts_t, cluster_id)
    faces_t = torch.from_numpy(cluster_faces.astype(np.int64)).to(verts_t.device)
    colors_dec = cluster_pool(colors.to(verts_t.device), cluster_id) if colors is not None else None
    return verts_dec, faces_t, colors_dec


_ENCODER: Optional[ClipEncoder] = None
_ENCODER_FAILED = False


def get_clip_encoder(model_name: str = "openai/clip-vit-base-patch32") -> Optional[ClipEncoder]:
    """Lazily load and cache a process-wide :class:`ClipEncoder`.

    Returns ``None`` (never raises) if the encoder can't be constructed —
    callers must treat that as "skip image-grounding," not a fatal error.
    """
    global _ENCODER, _ENCODER_FAILED
    if _ENCODER is not None:
        return _ENCODER
    if _ENCODER_FAILED:
        return None
    try:
        _ENCODER = ClipEncoder(model_name=model_name)
    except Exception:
        _ENCODER_FAILED = True
        return None
    return _ENCODER
