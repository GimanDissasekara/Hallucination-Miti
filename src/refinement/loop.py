"""Iterative refinement loop: repair → render → detect → ground → refine. v2.

Upgrades over v1
----------------
* **Topology-repair stage** — floaters/degenerate faces/holes are corrected
  structurally before geometric refinement (smoothing alone cannot change
  topology, which is why v1 scores never moved).
* **Pluggable detectors** — consistency / Janus / depth-anomaly / VLM
  detectors run per iteration and are max-fused (see ``detectors.py``).
* **Projection-based grounding** — fused view severities are splatted onto
  the actually-visible vertices (z-buffer test), so dense Fibonacci scans
  contribute real spatial signal.
* **Convergence control** — per-iteration metrics, early stopping with
  patience, best-iterate tracking, and a JSON history written next to the
  outputs for experiment analysis.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import trimesh

from critic import CriticConfig, build_critic
from optimizer import taubin_smooth
from grounding import (
    build_region_weights,
    map_views_to_vertex_bias,
    project_view_scores_to_vertices,
)
from renderer import render_views, view_angle_map

from .detectors import (
    ConsistencyDetector,
    DepthAnomalyDetector,
    DetectionContext,
    ImageReferenceDetector,
    JanusDetector,
    ViewDetector,
    VLMDetector,
    fuse_detections,
)
from .optimizers import AnchoredLaplacianOptimizer, MeshOptimizer
from .repair import RepairConfig, RepairReport, repair_topology

logger = logging.getLogger(__name__)


def _scale_optimizer_steps(optimizer, factor: float) -> None:
    """Shrink (factor<1) or restore (factor=1) an optimizer's step size.

    Optional protocol method — a no-op for optimizers that don't implement
    ``scale_steps`` (e.g. Taubin). Used by the loop to back a guidance
    optimizer off after it produced a destructive (area-exploding) edit.
    """
    fn = getattr(optimizer, "scale_steps", None)
    if callable(fn):
        try:
            fn(float(factor))
        except Exception:  # a misbehaving optimizer must not crash the loop
            pass


def _optimizer_has_guidance(optimizer) -> bool:
    """True if the optimizer contains a *guidance* stage (SDS/CLIP) that can be
    switched off, leaving a safe smoother to keep correcting on its own.

    A composite reports guidance if any child is guidance; a bare optimizer
    reports its own ``is_guidance`` flag.
    """
    children = getattr(optimizer, "optimizers", None)
    if children is not None:
        return any(getattr(o, "is_guidance", False) for o in children)
    return bool(getattr(optimizer, "is_guidance", False))


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RefinementLoopConfig:
    outer_iters: int = 5

    # Rendering / view sampling
    render_views: bool = True
    view_size: int = 256
    num_views: int = 0
    view_method: str = "fibonacci"
    fov_deg: float = 45.0
    edge_threshold: float = 0.35
    # "hash" per-face hues (embedding consistency checks) or "uniform" neutral
    # gray — use "uniform" whenever a VLM/CLIP judges the RGB renders.
    view_color_mode: str = "hash"

    # Detection
    consistency_threshold: float = 0.85
    sigma_deg: float = 35.0
    use_janus: bool = True
    janus_threshold: float = 0.90
    use_depth_anomaly: bool = True
    detector_weights: Dict[str, float] = field(default_factory=dict)

    # Image-grounded detection — the input photo the mesh was reconstructed
    # from. Unset by default (most callers, e.g. ablation.py, have no photo);
    # the live server passes this so the loop stops being fully image-blind.
    reference_image: Optional[Path] = None
    use_image_reference: bool = True
    image_reference_threshold: float = 0.75

    # View → vertex grounding
    projection_grounding: bool = True
    projection_grid: int = 96
    view_extent: float = 0.3          # legacy directional fallback
    normal_threshold: float = 0.2     # legacy directional fallback

    # Region weights
    top_fraction: float = 0.1
    expand_hops: int = 1
    min_weight: float = 0.1
    max_weight: float = 1.0

    # Topology repair
    repair_topology: bool = True
    repair_every: int = 0             # 0 = first iteration only
    min_face_fraction: float = 0.01
    fill_holes: bool = True
    # Volumetric re-extraction (see repair.voxel_repair). Off by default: it
    # rewrites the mesh wholesale, which is the right move for a badly
    # hallucinated generation and the wrong one for an already-clean mesh.
    voxel_repair: bool = False
    voxel_resolution: int = 128
    voxel_close_radius: int = 2
    # Image-guided (visual-hull) carving inside volumetric repair: use the
    # reference photo's silhouette to restore holes/outline the generator
    # dropped (the topological fix vertex-motion cannot make). Needs
    # voxel_repair=True and reference_image set. Off by default.
    visual_hull: bool = False

    # Convergence
    early_stop: bool = True
    score_tol: float = 1e-3
    patience: int = 2
    keep_best: bool = True
    severity_weight: float = 0.3      # weight of view severity in loop score
    save_history: bool = True

    # Geometry-preservation guard. Stops the loop from "correcting" a good mesh
    # by deleting real structure (e.g. a flower's petals): the score otherwise
    # *rewards* fewer components / lower genus, so keep_best would select the
    # most-destroyed iteration. Any iteration that loses more than
    # `max_geometry_loss` of the original surface area is disqualified from being
    # kept; if every edit is that destructive, the loop returns the ORIGINAL mesh
    # unchanged. `fidelity_weight` also adds geometry-loss into the combined
    # score so the least-destructive valid edit wins.
    # The guard is symmetric: `max_geometry_growth` disqualifies iterations whose
    # area GREW past the cap. High-frequency crumpling (noisy SDS/CLIP gradients
    # turning the surface into fuzz) inflates area — a one-sided loss check
    # would wave that through even though the mesh is visibly destroyed.
    # `geometry_tolerance` is a dead-band on the *soft* fidelity penalty only:
    # area drift below it is the inevitable by-product of any real edit
    # (denoising slightly shrinks a rough surface), and since the best-candidate
    # search is seeded with the unedited mesh, penalising every ppm of drift at
    # weight 2.0 would mean no edit could ever beat "do nothing". The hard
    # disqualification caps above are NOT dead-banded.
    fidelity_weight: float = 2.0
    max_geometry_loss: float = 0.12
    max_geometry_growth: float = 0.15
    geometry_tolerance: float = 0.02


# ---------------------------------------------------------------------------
# Fast per-iteration metrics (position sensitive, deterministic)
# ---------------------------------------------------------------------------

@dataclass
class LoopMetrics:
    """Cheap, fully vectorised quality metrics computed every iteration.

    Unlike the discriminator's subsampled spectral metrics, every term here
    is deterministic and computed on the full mesh, and the spectral and
    face-quality terms are *position dependent*, so they actually respond to
    geometric refinement (not only to topology edits).
    """
    loop_score: float = 0.0
    components: int = 0
    genus: float = 0.0
    euler_char: float = 0.0
    spectral_irregularity: float = 0.0
    quality_penalty: float = 0.0
    comp_penalty: float = 0.0
    genus_penalty: float = 0.0
    spec_penalty: float = 0.0


def compute_loop_metrics(mesh: trimesh.Trimesh) -> LoopMetrics:
    m = LoopMetrics()
    n = int(mesh.vertices.shape[0])
    if n == 0:
        return m

    edges = mesh.edges_unique
    e = int(len(edges))
    f = int(mesh.faces.shape[0])

    m.euler_char = float(n - e + f)
    m.genus = float((2.0 - m.euler_char) / 2.0)

    # Connected components (scipy — fast even at 500k vertices)
    if e > 0:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        A = csr_matrix((np.ones(e), (edges[:, 0], edges[:, 1])), shape=(n, n))
        n_comp, _ = connected_components(A, directed=False)
        m.components = int(n_comp)
    else:
        m.components = n

    # Spectral irregularity: coefficient of variation of the inverse-edge-
    # length weighted vertex degree (position dependent — smoothing that
    # equalises edge lengths lowers it).
    if e > 0:
        verts = mesh.vertices.astype(np.float64)
        lengths = np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1)
        scale = float(np.mean(lengths))
        w = scale / np.maximum(lengths, 1e-12)   # dimensionless weights
        deg_w = np.zeros(n)
        np.add.at(deg_w, edges[:, 0], w)
        np.add.at(deg_w, edges[:, 1], w)
        mean_d = float(np.mean(deg_w))
        if mean_d > 1e-12:
            m.spectral_irregularity = float(np.std(deg_w) / mean_d)

    m.quality_penalty = _face_quality_penalty(mesh)

    m.comp_penalty = float(np.clip((m.components - 1) / 5.0, 0.0, 1.0))
    m.genus_penalty = float(np.clip(abs(m.genus) / 10.0, 0.0, 1.0))
    m.spec_penalty = float(np.clip(m.spectral_irregularity / 1.5, 0.0, 1.0))

    m.loop_score = float(np.clip(
        0.30 * m.comp_penalty
        + 0.20 * m.genus_penalty
        + 0.20 * m.spec_penalty
        + 0.30 * m.quality_penalty,
        0.0, 1.0,
    ))
    return m


def _face_quality_penalty(mesh: trimesh.Trimesh) -> float:
    """Vectorised face-quality penalty: aspect ratio + degenerate fraction +
    non-2-manifold edge fraction (boundary or over-shared edges)."""
    faces = mesh.faces
    if faces.shape[0] == 0:
        return 0.0
    verts = mesh.vertices.astype(np.float64)

    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    a = np.linalg.norm(v1 - v0, axis=1)
    b = np.linalg.norm(v2 - v1, axis=1)
    c = np.linalg.norm(v0 - v2, axis=1)
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

    s_semi = (a + b + c) / 2.0
    inradius = np.where(s_semi > 1e-12, areas / s_semi, 0.0)
    longest = np.maximum(np.maximum(a, b), c)
    aspect = np.where(
        inradius > 1e-12,
        longest / np.maximum(2.0 * inradius, 1e-12),
        1e6,
    )
    aspect = np.clip(aspect, 1.0, 1e6)

    degenerate_frac = float(np.mean(areas < 1e-10))

    # Edge-manifoldness via unique counts on sorted face edges (vectorised).
    edges_sorted = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges_sorted, axis=0, return_counts=True)
    nm_fraction = float(np.mean(counts != 2))

    ar_penalty = min(1.0, (float(np.mean(aspect)) - 1.0) / 20.0)
    deg_penalty = min(1.0, degenerate_frac / 0.05)
    nm_penalty = min(1.0, nm_fraction / 0.10)
    return float(0.4 * ar_penalty + 0.3 * deg_penalty + 0.3 * nm_penalty)


def _reference_areas(mesh: trimesh.Trimesh) -> tuple:
    """``(ref_area, ref_area_low)`` — the guard's growth and loss references.

    ``ref_area`` is the raw surface area (the GROWTH reference).

    ``ref_area_low`` is the area of a lightly smoothed copy — i.e. the mesh's
    surface area with its own high-frequency roughness removed — and is the
    LOSS reference. Raw area over-counts by however much noise the mesh
    carries, so judging loss against it punishes denoising in proportion to how
    much the mesh NEEDED denoising (a perfect cleanup of a very rough input
    would read as 15%+ "destroyed"). Deleting real structure drops the area
    BELOW this smooth baseline and is still caught; denoising only ever
    approaches it from above. Taubin is non-shrinking, so the baseline is not
    systematically underestimated; for already-smooth meshes the two references
    coincide and nothing changes.

    Called once on the input and again after the repair stage — see the
    re-baselining note in :func:`run_refinement_loop`.
    """
    try:
        ref_area = float(mesh.area)
    except Exception:
        return 0.0, 0.0
    ref_area_low = ref_area
    if ref_area > 0.0:
        try:
            smooth_ref = taubin_smooth(
                mesh.copy(), np.ones(mesh.vertices.shape[0]), iterations=10
            )
            ref_area_low = min(ref_area, float(smooth_ref.area))
        except Exception:
            pass
    return ref_area, ref_area_low


def _geometry_loss(mesh: trimesh.Trimesh, ref_area: float) -> float:
    """Fraction of the original surface area lost (0 = preserved → 1 = gone).

    Surface area is the reliable signal: deleting components/petals drops it
    sharply, while legitimate cleanup (merging duplicate vertices, removing
    degenerate/duplicate faces) leaves it essentially unchanged. Vertex/face
    counts are *not* used — vertex welding alone can cut the count by 3x with no
    geometry lost, which would falsely trip the guard.
    """
    if ref_area <= 1e-12:
        return 0.0
    try:
        area = float(mesh.area)
    except Exception:
        return 0.0
    return float(np.clip(1.0 - area / ref_area, 0.0, 1.0))


def _geometry_growth(mesh: trimesh.Trimesh, ref_area: float) -> float:
    """Fractional surface-area GROWTH over the original (0 = same, 1 = doubled).

    The mirror of :func:`_geometry_loss`: crumpling a surface into high-frequency
    spikes inflates its area dramatically (fuzz multiplies surface), so growth is
    the reliable signal for "the optimizer noised the mesh into fur" — the exact
    failure the loss-only guard could not see. Capped at 1 so a pathological
    blow-up doesn't dominate the combined score beyond disqualification.
    """
    if ref_area <= 1e-12:
        return 0.0
    try:
        area = float(mesh.area)
    except Exception:
        return 0.0
    return float(np.clip(area / ref_area - 1.0, 0.0, 1.0))


def _fidelity_penalty(geom_loss: float, geom_growth: float, tolerance: float) -> float:
    """Soft geometry-distortion penalty with a dead-band.

    Only the drift BEYOND ``tolerance`` (in each direction) is charged. See the
    ``geometry_tolerance`` comment on :class:`RefinementLoopConfig` for why the
    dead-band exists; the hard disqualification caps are applied to the raw
    values, never through this function.
    """
    return max(0.0, geom_loss - tolerance) + max(0.0, geom_growth - tolerance)


# ---------------------------------------------------------------------------
# Loop result / history
# ---------------------------------------------------------------------------

@dataclass
class IterationRecord:
    iteration: int
    combined_score: float
    loop_score: float
    components: int
    genus: float
    spectral_irregularity: float
    quality_penalty: float
    mean_view_severity: float
    max_view_severity: float
    mean_weight: float
    seconds: float


@dataclass
class RefinementLoopResult:
    mesh: trimesh.Trimesh
    weights_last: np.ndarray
    history: List[IterationRecord] = field(default_factory=list)
    score_before: float = 0.0
    score_after: float = 0.0
    best_iteration: int = -1
    repair_report: Optional[RepairReport] = None
    metrics_before: Optional[LoopMetrics] = None
    metrics_after: Optional[LoopMetrics] = None


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_refinement_loop(
    mesh: trimesh.Trimesh,
    output_dir: Path,
    *,
    config: RefinementLoopConfig,
    optimizer: MeshOptimizer,
    critic=None,
    detector=None,
    detectors: Optional[List[ViewDetector]] = None,
    on_event: Optional[Callable[[dict], None]] = None,
) -> RefinementLoopResult:
    """Run the iterative repair→render→detect→ground→refine loop.

    Parameters
    ----------
    optimizer : pluggable :class:`MeshOptimizer` (geometry correction).
    critic    : per-vertex anomaly scorer; heuristic critic by default.
    detector  : optional LLaVA detector (back-compat); wrapped into a
                :class:`VLMDetector` automatically.
    detectors : explicit detector list; overrides the config-built default
                set (use for ablations).
    on_event  : optional callback invoked with a small dict at each stage
                (``repair`` / ``render`` / ``detect`` / ``iteration`` …) so a
                server can stream the live detect-and-correct progress. Never
                allowed to break the loop (exceptions are swallowed).
    """

    def emit(event_type: str, **payload) -> None:
        if on_event is None:
            return
        try:
            on_event({"type": event_type, **payload})
        except Exception:  # a flaky listener must never crash refinement
            pass

    output_dir.mkdir(parents=True, exist_ok=True)

    if critic is None:
        critic = build_critic(CriticConfig())

    if detectors is None:
        detectors = _default_detectors(config, detector)

    view_angles = None
    if config.render_views:
        view_angles = view_angle_map(config.num_views, config.view_method)

    # ── Initial metrics ────────────────────────────────────────────────────
    before = compute_loop_metrics(mesh)
    # Snapshot the ORIGINAL geometry: it is both the fidelity reference and the
    # fallback the loop returns if every edit turns out to be destructive.
    orig_vertices = mesh.vertices.copy()
    orig_faces = mesh.faces.copy()
    ref_area, ref_area_low = _reference_areas(mesh)
    logger.info(
        "Initial: loop_score=%.3f components=%d genus=%.1f quality=%.3f",
        before.loop_score, before.components, before.genus, before.quality_penalty,
    )
    emit(
        "loop_start",
        outer_iters=int(max(1, config.outer_iters)),
        loop_score=before.loop_score,
        components=before.components,
        genus=before.genus,
        quality_penalty=before.quality_penalty,
    )

    repair_report: Optional[RepairReport] = None
    optimizer.reset(mesh)

    # Hand the adaptive-schedule horizon to the optimizer (if it supports one),
    # so the energy weights ramp denoise→fidelity across the whole loop.
    if hasattr(optimizer, "total_outer"):
        try:
            optimizer.total_outer = int(max(1, config.outer_iters))
        except Exception:
            pass

    weights_last = np.ones((mesh.vertices.shape[0],), dtype=float)
    history: List[IterationRecord] = []

    best_score = float("inf")
    best_iteration = -1
    best_vertices: Optional[np.ndarray] = None
    best_faces: Optional[np.ndarray] = None
    stale_iters = 0

    # ── Rollback + backoff state ────────────────────────────────────────────
    # The mesh state the NEXT iteration continues from. A destructive edit is
    # rolled back to this instead of compounding onto the damage (which is what
    # let a 12-iteration run explode area 31%→71% and early-stop at 2). Updated
    # to the repaired mesh after the repair stage, and to each accepted edit.
    last_good_vertices = mesh.vertices.copy()
    last_good_faces = mesh.faces.copy()
    # Monotone step-size backoff: each consecutive destructive edit halves the
    # guidance optimizers' step, so the retry produces a gentler, acceptable
    # edit rather than the same explosion. Never increased mid-run (a working
    # step size, once found, is kept).
    step_scale = 1.0
    reject_streak = 0
    max_reject_streak = max(3, int(config.patience) + 2)

    for outer_iter in range(int(max(1, config.outer_iters))):
        t0 = time.perf_counter()

        # ── Stage 1: topology repair ──────────────────────────────────────
        do_repair = config.repair_topology and (
            outer_iter == 0
            or (config.repair_every > 0 and outer_iter % config.repair_every == 0)
        )
        if do_repair:
            repaired, report = repair_topology(
                mesh,
                RepairConfig(
                    min_face_fraction=config.min_face_fraction,
                    fill_holes=config.fill_holes,
                    voxel_repair=config.voxel_repair,
                    voxel_resolution=config.voxel_resolution,
                    voxel_close_radius=config.voxel_close_radius,
                    visual_hull=config.visual_hull,
                    reference_image=config.reference_image,
                ),
            )
            if report.actions:
                logger.info(
                    "iter %d repair: %s (components %d→%d, faces %d→%d, "
                    "area %.4f→%.4f, watertight=%s) [voxel: %s]",
                    outer_iter, ",".join(report.actions),
                    report.components_before, report.components_after,
                    report.faces_before, report.faces_after,
                    report.area_before, report.area_after,
                    report.watertight_after, report.voxel_note or "off",
                )
                mesh = repaired

                # ── Re-baseline the geometry guard ────────────────────────
                # The guard exists to stop the OPTIMIZER from shredding the
                # mesh, and repair is not the optimizer. Repair legitimately
                # removes area — that is its whole job: deleting floaters,
                # dropping duplicate/degenerate faces, and (with volumetric
                # re-extraction) discarding every internal shell can easily
                # exceed the 12% loss cap on a badly hallucinated mesh.
                # Measured against the PRE-repair area, a successful repair
                # therefore spends the entire guard budget before refinement
                # has taken a single step, so every subsequent iteration is
                # disqualified and the loop returns the input unchanged — the
                # exact "it never fixes anything" failure. Re-measuring here
                # makes the guard asymmetric in the intended way: repair is
                # unguarded, refinement is guarded against the repaired mesh.
                #
                # The fallback snapshot moves too: if no refinement step ever
                # improves on it, the right thing to return is the REPAIRED
                # mesh (already better than the input), not the raw input.
                ref_area, ref_area_low = _reference_areas(mesh)
                orig_vertices = mesh.vertices.copy()
                orig_faces = mesh.faces.copy()
                # Refinement continues (and rolls back) from the repaired mesh.
                last_good_vertices = mesh.vertices.copy()
                last_good_faces = mesh.faces.copy()

                optimizer.reset(mesh)
                emit(
                    "repair",
                    iteration=outer_iter,
                    actions=list(report.actions),
                    components_before=report.components_before,
                    components_after=report.components_after,
                    genus_before=report.genus_before,
                    genus_after=report.genus_after,
                    faces_before=report.faces_before,
                    faces_after=report.faces_after,
                    voxel_repaired=report.voxel_repaired,
                    voxel_note=report.voxel_note,
                    watertight=report.watertight_after,
                )
            if repair_report is None:
                repair_report = report

        # ── Stage 2: render ───────────────────────────────────────────────
        rgb_views: Dict[str, Path] = {}
        depth_views: Dict[str, Path] = {}
        sil_views: Dict[str, Path] = {}
        if config.render_views:
            emit("render", iteration=outer_iter, num_views=config.num_views or 6)
            iter_dir = output_dir / "views" / f"iter_{outer_iter:03d}"
            views = render_views(
                mesh,
                iter_dir,
                resolution=(config.view_size, config.view_size),
                n_views=config.num_views,
                view_method=config.view_method,
                fov_deg=config.fov_deg,
                edge_threshold=config.edge_threshold,
                color_mode=config.view_color_mode,
            )
            rgb_views = {k[:-len("_rgb")]: v for k, v in views.items() if k.endswith("_rgb")}
            depth_views = {k[:-len("_depth")]: v for k, v in views.items() if k.endswith("_depth")}
            sil_views = {k[:-len("_silhouette")]: v for k, v in views.items() if k.endswith("_silhouette")}

        # ── Stage 3: detect ───────────────────────────────────────────────
        fused_scores: Dict[str, float] = {}
        global_bias = 0.0
        image_ref_status = None
        if rgb_views or depth_views:
            ctx = DetectionContext(
                mesh=mesh,
                rgb_views=rgb_views,
                depth_views=depth_views,
                silhouette_views=sil_views,
                view_angles=view_angles,
                iteration=outer_iter,
            )
            results = [d.detect(ctx) for d in detectors]
            fused_scores, global_bias, _ = fuse_detections(
                results, weights=config.detector_weights
            )

            # ImageReferenceDetector never contributes to fused_scores/top_views
            # (a whole-image signal has no per-vertex locality) — surface its
            # status separately so the live UI can show whether the photo
            # comparison actually ran, was skipped (mesh too large), or CLIP
            # wasn't available, instead of it being silently invisible.
            image_ref_result = next((r for r in results if r.name == "image_reference"), None)
            if image_ref_result is not None:
                image_ref_status = {
                    "applied": bool(image_ref_result.notes and image_ref_result.notes[0].startswith("clip_sim")),
                    "similarity": (
                        float(image_ref_result.notes[0].split("=")[1])
                        if image_ref_result.notes and image_ref_result.notes[0].startswith("clip_sim")
                        else None
                    ),
                    "note": image_ref_result.notes[0] if image_ref_result.notes else None,
                    "silhouette_iou": next(
                        (float(n.split("=")[1]) for n in image_ref_result.notes
                         if n.startswith("silhouette_iou=") and not n.endswith("unavailable")),
                        None,
                    ),
                }

        severities = list(fused_scores.values())
        mean_sev = float(np.mean(severities)) if severities else 0.0
        max_sev = float(np.max(severities)) if severities else 0.0
        if fused_scores or image_ref_status is not None:
            top_views = sorted(
                fused_scores.items(), key=lambda kv: kv[1], reverse=True
            )[:3]
            emit(
                "detect",
                iteration=outer_iter,
                mean_severity=mean_sev,
                max_severity=max_sev,
                n_views=len(fused_scores),
                top_views=[{"view": v, "severity": float(s)} for v, s in top_views],
                image_reference=image_ref_status,
            )

        # ── Stage 4: ground ───────────────────────────────────────────────
        bias_weights = None
        if fused_scores:
            if config.projection_grounding and view_angles:
                bias_weights = project_view_scores_to_vertices(
                    mesh, fused_scores, view_angles,
                    grid_size=config.projection_grid,
                    fov_deg=config.fov_deg,
                )
            else:
                bias_weights = map_views_to_vertex_bias(
                    mesh, fused_scores,
                    view_extent=config.view_extent,
                    normal_threshold=config.normal_threshold,
                    view_angles=view_angles,
                )

        scores = critic.score(mesh)
        weights_last = build_region_weights(
            mesh,
            scores,
            top_fraction=config.top_fraction,
            min_weight=config.min_weight,
            max_weight=config.max_weight,
            expand_hops=config.expand_hops,
            global_bias=global_bias,
            bias_weights=bias_weights,
        )

        # ── Baseline candidate (iter 0 only) ──────────────────────────────
        # Score the UNEDITED (post-repair) mesh with the same formula, using
        # this iteration's detection — the views were rendered from exactly
        # this mesh, so severity and metrics are aligned. Seeding best_* with
        # it means an optimizer edit is only ever kept if it actually BEATS
        # the mesh we started from; before this, best_score started at +inf,
        # so the first non-destructive edit always "won" even when it was
        # strictly worse than the input.
        if outer_iter == 0 and config.keep_best:
            base_metrics = compute_loop_metrics(mesh)
            base_combined = float(
                (1.0 - config.severity_weight) * base_metrics.loop_score
                + config.severity_weight * mean_sev
                + config.fidelity_weight * _fidelity_penalty(
                    _geometry_loss(mesh, ref_area_low),
                    _geometry_growth(mesh, ref_area),
                    config.geometry_tolerance,
                )
            )
            best_score = base_combined
            best_iteration = -1                    # -1 = "input mesh kept"
            best_vertices = mesh.vertices.copy()
            best_faces = mesh.faces.copy()
            logger.info("baseline (pre-edit): combined=%.4f", base_combined)

        # ── Stage 5: refine ───────────────────────────────────────────────
        mesh = optimizer.step(mesh, weights_last, outer_iter=outer_iter)

        # ── Stage 6: evaluate / convergence ───────────────────────────────
        metrics = compute_loop_metrics(mesh)
        geom_loss = _geometry_loss(mesh, ref_area_low)
        geom_growth = _geometry_growth(mesh, ref_area)
        combined = float(
            (1.0 - config.severity_weight) * metrics.loop_score
            + config.severity_weight * mean_sev
            # penalise geometry distortion in BOTH directions: lost structure
            # (deleted parts) and grown structure (noise-inflated surface)
            + config.fidelity_weight * _fidelity_penalty(
                geom_loss, geom_growth, config.geometry_tolerance
            )
        )

        record = IterationRecord(
            iteration=outer_iter,
            combined_score=combined,
            loop_score=metrics.loop_score,
            components=metrics.components,
            genus=metrics.genus,
            spectral_irregularity=metrics.spectral_irregularity,
            quality_penalty=metrics.quality_penalty,
            mean_view_severity=mean_sev,
            max_view_severity=max_sev,
            mean_weight=float(np.mean(weights_last)) if weights_last.size else 0.0,
            seconds=time.perf_counter() - t0,
        )
        history.append(record)
        logger.info(
            "iter %d: combined=%.4f loop=%.4f severity(mean)=%.3f comps=%d [%.1fs]",
            outer_iter, combined, metrics.loop_score, mean_sev, metrics.components,
            record.seconds,
        )
        emit(
            "iteration",
            iteration=outer_iter,
            combined=combined,
            loop_score=metrics.loop_score,
            components=metrics.components,
            genus=metrics.genus,
            spectral_irregularity=metrics.spectral_irregularity,
            quality_penalty=metrics.quality_penalty,
            mean_severity=mean_sev,
            geometry_loss=geom_loss,
            geometry_growth=geom_growth,
            seconds=record.seconds,
        )

        # An edit that deleted real structure (area loss past the guard) or
        # crumpled the surface into noise (area growth past the cap) preserves
        # nothing worth keeping — that is what prevents the loop from shredding
        # a good mesh.
        preserved = (
            geom_loss <= config.max_geometry_loss
            and geom_growth <= config.max_geometry_growth
        )

        if preserved:
            # Valid, non-destructive edit. Refine onward from it and, having
            # produced a safe step at the current strength, stop backing off.
            reject_streak = 0
            last_good_vertices = mesh.vertices.copy()
            last_good_faces = mesh.faces.copy()
            if combined < best_score - config.score_tol:
                best_score = combined
                best_iteration = outer_iter
                best_vertices = mesh.vertices.copy()
                best_faces = mesh.faces.copy()
                stale_iters = 0
            else:
                # Valid but no longer improving — this is genuine convergence,
                # so it counts toward the no-improvement patience.
                stale_iters += 1
                if config.early_stop and stale_iters >= config.patience:
                    logger.info(
                        "Early stop at iter %d (no improvement > %.0e for %d iters).",
                        outer_iter, config.score_tol, config.patience,
                    )
                    break
        else:
            # Destructive edit. Do NOT keep it and do NOT let the damage compound
            # into the next iteration: roll the mesh back to the last good state.
            # A destructive edit is not convergence, so it does NOT count toward
            # the no-improvement patience.
            reject_streak += 1
            mesh = trimesh.Trimesh(
                vertices=last_good_vertices, faces=last_good_faces, process=False
            )

            if (reject_streak >= max_reject_streak and step_scale > 0.0
                    and _optimizer_has_guidance(optimizer)):
                # The risky guidance (SDS/CLIP) keeps inflating the surface even
                # backed off, so its residual distortion penalty masks any real
                # correction. Turn guidance OFF entirely and let the safe,
                # region-weighted smoother finish correcting the *flagged*
                # hallucination hotspots on its own — that is the reliable
                # corrector. Give the smoother-only phase a fresh patience budget.
                step_scale = 0.0
                reject_streak = 0
                logger.info(
                    "iter %d: guidance disabled after repeated rejection — "
                    "continuing with the safe smoother only so the detected "
                    "hallucinations still get corrected.",
                    outer_iter,
                )
            else:
                # Halve the (guidance) step and retry a gentler edit from the
                # good mesh. When there is no guidance to isolate, this scales
                # the smoother instead (an over-smoothing edit backing off).
                step_scale *= 0.5
                logger.info(
                    "iter %d rejected: geometry loss %.2f (max %.2f) / growth %.2f "
                    "(max %.2f) — rolling back, step x%.3f, retry %d/%d",
                    outer_iter, geom_loss, config.max_geometry_loss,
                    geom_growth, config.max_geometry_growth,
                    step_scale, reject_streak, max_reject_streak,
                )

            optimizer.reset(mesh)
            _scale_optimizer_steps(optimizer, step_scale)

            if reject_streak >= max_reject_streak:
                # Even smoother-only (or a guidance-free optimizer) cannot make a
                # geometry-preserving edit — nothing safe left to try.
                logger.info(
                    "Stopping at iter %d: no geometry-preserving edit exists "
                    "(step x%.3f).", outer_iter, step_scale,
                )
                break

    # ── Finalise ──────────────────────────────────────────────────────────
    if config.keep_best:
        if best_vertices is not None:
            mesh = trimesh.Trimesh(vertices=best_vertices, faces=best_faces, process=False)
        else:
            # Every edit was too destructive (or none improved) — the original
            # mesh was already the best option, so return it untouched rather
            # than a shredded "correction".
            logger.info("No geometry-preserving improvement found — keeping the original mesh.")
            mesh = trimesh.Trimesh(vertices=orig_vertices, faces=orig_faces, process=False)

    after = compute_loop_metrics(mesh)

    result = RefinementLoopResult(
        mesh=mesh,
        weights_last=weights_last,
        history=history,
        score_before=before.loop_score,
        score_after=after.loop_score,
        best_iteration=best_iteration,
        repair_report=repair_report,
        metrics_before=before,
        metrics_after=after,
    )

    if config.save_history:
        _save_history(output_dir / "loop_history.json", config, result)

    emit(
        "loop_done",
        score_before=result.score_before,
        score_after=result.score_after,
        best_iteration=result.best_iteration,
        components_after=after.components,
        genus_after=after.genus,
    )

    return result


def _default_detectors(
    config: RefinementLoopConfig,
    llava_detector=None,
) -> List[ViewDetector]:
    detectors: List[ViewDetector] = [
        ConsistencyDetector(
            sigma_deg=config.sigma_deg,
            similarity_threshold=config.consistency_threshold,
        ),
    ]
    if config.use_janus:
        detectors.append(JanusDetector(sim_threshold=config.janus_threshold))
    if config.use_depth_anomaly:
        detectors.append(DepthAnomalyDetector())
    if config.reference_image is not None and config.use_image_reference:
        detectors.append(ImageReferenceDetector(
            reference_image=config.reference_image,
            sim_threshold=config.image_reference_threshold,
        ))
    if llava_detector is not None:
        detectors.append(VLMDetector(detector=llava_detector))
    return detectors


def _save_history(path: Path, config: RefinementLoopConfig, result: RefinementLoopResult) -> None:
    try:
        payload = {
            "config": asdict(config),
            "score_before": result.score_before,
            "score_after": result.score_after,
            "best_iteration": result.best_iteration,
            "metrics_before": asdict(result.metrics_before) if result.metrics_before else None,
            "metrics_after": asdict(result.metrics_after) if result.metrics_after else None,
            "repair": result.repair_report.to_dict() if result.repair_report else None,
            "iterations": [asdict(r) for r in result.history],
        }
        path.write_text(json.dumps(payload, indent=2, default=str))
    except Exception as exc:
        logger.warning("Could not write loop history: %s", exc)


def default_optimizer() -> AnchoredLaplacianOptimizer:
    return AnchoredLaplacianOptimizer()
