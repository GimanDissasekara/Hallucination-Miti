"""View-consistency checks — v2.

Upgrades over v1 (which only compared 3 fixed canonical pairs):

1. **All-pairs angularly-weighted consistency** — every rendered view is
   compared against its angular neighbours on the view sphere. Views that
   disagree with nearby cameras (where appearance *should* be similar) are
   flagged. This makes dense Fibonacci scans (36/100 views) actually
   contribute detection signal instead of being ignored.
2. **Janus detection** — near-opposite view pairs are compared after
   horizontally mirroring one image. Anomalously *high* mirrored similarity
   between front-and-back style views is the classic signature of the Janus
   (duplicated-face) artifact.
3. **Depth-discontinuity density** — per-view depth maps are screened for
   internal depth tears (floating geometry produces dense depth edges inside
   the silhouette).
4. **Silhouette fragmentation** — multiple disconnected silhouette islands in
   a single view directly expose floating-blob hallucinations.

The public entry point ``check_view_consistency`` stays backward compatible:
the legacy canonical-pair behaviour is used as a fallback when camera angles
cannot be recovered.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image


DEFAULT_PAIRS = (
    ("front", "back"),
    ("left", "right"),
    ("top", "bottom"),
)


@dataclass
class ConsistencyResult:
    view_scores: Dict[str, float]
    pair_scores: Dict[Tuple[str, str], float]
    # Per-signal breakdown: signal name -> {view -> severity}
    signal_scores: Dict[str, Dict[str, float]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Image embedding
# ---------------------------------------------------------------------------

def _embed_image(path: Path, size: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """Return (embedding, horizontally-flipped embedding) for one image."""
    image = Image.open(path).convert("L")
    image = image.resize((size, size))
    arr = np.asarray(image, dtype=np.float32)
    flipped = arr[:, ::-1]

    def _norm(a: np.ndarray) -> np.ndarray:
        v = a.reshape(-1)
        n = np.linalg.norm(v)
        return v if n == 0.0 else v / n

    return _norm(arr), _norm(flipped)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def embed_views(view_paths: Dict[str, Path], size: int = 32):
    """Embed every view; returns (embeddings, flipped_embeddings)."""
    embeddings: Dict[str, np.ndarray] = {}
    flipped: Dict[str, np.ndarray] = {}
    for name, path in view_paths.items():
        try:
            emb, emb_f = _embed_image(path, size=size)
        except Exception:
            continue
        embeddings[name] = emb
        flipped[name] = emb_f
    return embeddings, flipped


# ---------------------------------------------------------------------------
# Signal 1: angularly-weighted all-pairs consistency
# ---------------------------------------------------------------------------

def angular_consistency_scores(
    embeddings: Dict[str, np.ndarray],
    view_angles: Dict[str, Tuple[float, float]],
    sigma_deg: float = 35.0,
    similarity_threshold: float = 0.85,
    relative: bool = True,
) -> Tuple[Dict[str, float], Dict[Tuple[str, str], float]]:
    """Severity per view = angularly-weighted disagreement with neighbours.

    Pairs are weighted by ``exp(-(angle/sigma)^2)`` so that only views with
    overlapping appearance contribute.

    With ``relative=True`` (default) the per-view disagreement is normalised
    against the *median* disagreement of all views of this object. Nearby
    views always differ somewhat (the object rotates), so the absolute level
    is object- and renderer-dependent; what identifies a hallucinated region
    is a view that disagrees with its neighbours *more than is typical for
    this object*. ``1 - similarity_threshold`` sets how much excess
    disagreement maps to severity 1.
    """
    from renderer import view_direction

    names = [n for n in embeddings if n in view_angles]
    dirs = {n: view_direction(*view_angles[n]) for n in names}

    sev_num: Dict[str, float] = {n: 0.0 for n in embeddings}
    sev_den: Dict[str, float] = {n: 0.0 for n in embeddings}
    pair_scores: Dict[Tuple[str, str], float] = {}

    scale = max(1.0 - similarity_threshold, 1e-6)

    # Adapt the angular kernel to the view density: with sparse schedules
    # (e.g. 6–8 views, ~60–70° apart) a fixed 35° kernel would reject every
    # pair. Widen sigma to cover at least the nearest-neighbour spacing.
    if len(names) >= 2:
        angle_mat: Dict[str, list] = {n: [] for n in names}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                cos_ang = float(np.clip(np.dot(dirs[a], dirs[b]), -1.0, 1.0))
                ang = math.degrees(math.acos(cos_ang))
                angle_mat[a].append(ang)
                angle_mat[b].append(ang)
        mean_nn = float(np.mean([min(v) for v in angle_mat.values() if v]))
        sigma_deg = max(sigma_deg, 1.3 * mean_nn)

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            cos_ang = float(np.clip(np.dot(dirs[a], dirs[b]), -1.0, 1.0))
            angle_deg = math.degrees(math.acos(cos_ang))
            weight = math.exp(-((angle_deg / max(sigma_deg, 1e-6)) ** 2))
            if weight < 0.05:
                continue
            sim = _cosine(embeddings[a], embeddings[b])
            pair_scores[(a, b)] = sim
            dissim = max(0.0, 1.0 - sim)
            sev_num[a] += weight * dissim
            sev_num[b] += weight * dissim
            sev_den[a] += weight
            sev_den[b] += weight

    raw = {
        n: (sev_num[n] / sev_den[n]) if sev_den[n] > 0 else 0.0
        for n in embeddings
    }

    if relative and raw:
        baseline = float(np.median(list(raw.values())))
    else:
        baseline = 0.0

    scores = {
        n: float(np.clip((d - baseline) / scale, 0.0, 1.0))
        for n, d in raw.items()
    }
    return scores, pair_scores


# ---------------------------------------------------------------------------
# Signal 2: Janus (duplicated front) detection via mirrored opposite views
# ---------------------------------------------------------------------------

def janus_scores(
    embeddings: Dict[str, np.ndarray],
    flipped: Dict[str, np.ndarray],
    view_angles: Dict[str, Tuple[float, float]],
    opposite_tol_deg: float = 30.0,
    sim_threshold: float = 0.90,
) -> Dict[str, float]:
    """Flag near-opposite view pairs whose *mirrored* appearance matches.

    A healthy object looks different from the front and the back. A Janus
    artifact duplicates the front features on the back, so ``view_i`` and the
    horizontally-mirrored ``view_j`` (where the cameras are ~180° apart)
    become anomalously similar.
    """
    from renderer import view_direction

    names = [n for n in embeddings if n in view_angles]
    dirs = {n: view_direction(*view_angles[n]) for n in names}

    scores: Dict[str, float] = {n: 0.0 for n in embeddings}
    scale = max(1.0 - sim_threshold, 1e-6)

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            cos_ang = float(np.clip(np.dot(dirs[a], dirs[b]), -1.0, 1.0))
            angle_deg = math.degrees(math.acos(cos_ang))
            if angle_deg < 180.0 - opposite_tol_deg:
                continue
            sim = max(_cosine(embeddings[a], flipped[b]), _cosine(flipped[a], embeddings[b]))
            if sim <= sim_threshold:
                continue
            severity = float(np.clip((sim - sim_threshold) / scale, 0.0, 1.0))
            scores[a] = max(scores[a], severity)
            scores[b] = max(scores[b], severity)
    return scores


# ---------------------------------------------------------------------------
# Signal 3: depth-discontinuity density
# ---------------------------------------------------------------------------

def depth_edge_scores(
    depth_paths: Dict[str, Path],
    grad_threshold: float = 0.20,
    density_scale: float = 0.08,
    relative: bool = True,
) -> Dict[str, float]:
    """Severity per view from the density of internal depth tears.

    Floating geometry and torn surfaces create strong depth discontinuities
    *inside* the object region. Self-occlusion (ears in front of a body)
    produces such steps on perfectly healthy objects too, so by default the
    severity is *median-relative*: only views whose tear density exceeds the
    object's own median tear density are flagged —
    ``severity = (density - median) / density_scale``, clipped to [0, 1].
    """
    densities: Dict[str, float] = {}
    for name, path in depth_paths.items():
        try:
            arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
        except Exception:
            continue
        valid = arr > 0.0
        n_valid = int(valid.sum())
        if n_valid < 16:
            densities[name] = 0.0
            continue
        gy, gx = np.gradient(arr)
        grad = np.hypot(gx, gy)
        # Erode the valid mask by one pixel so the outer silhouette boundary
        # does not count as an internal discontinuity.
        interior = valid.copy()
        interior[1:, :] &= valid[:-1, :]
        interior[:-1, :] &= valid[1:, :]
        interior[:, 1:] &= valid[:, :-1]
        interior[:, :-1] &= valid[:, 1:]
        n_int = int(interior.sum())
        if n_int < 16:
            densities[name] = 0.0
            continue
        densities[name] = float((grad[interior] > grad_threshold).mean())

    if not densities:
        return {}

    baseline = float(np.median(list(densities.values()))) if relative else 0.0
    return {
        name: float(np.clip((d - baseline) / max(density_scale, 1e-6), 0.0, 1.0))
        for name, d in densities.items()
    }


# ---------------------------------------------------------------------------
# Signal 4: silhouette fragmentation
# ---------------------------------------------------------------------------

def silhouette_fragment_scores(
    silhouette_paths: Dict[str, Path],
    min_island_px: int = 8,
    islands_for_max: int = 5,
) -> Dict[str, float]:
    """Severity per view from the number of disconnected silhouette islands.

    A single solid object should produce one silhouette component per view;
    every extra island is direct 2D evidence of floating geometry.
    """
    from scipy import ndimage

    scores: Dict[str, float] = {}
    for name, path in silhouette_paths.items():
        try:
            arr = np.asarray(Image.open(path).convert("L"))
        except Exception:
            continue
        mask = arr > 127
        if not mask.any():
            scores[name] = 0.0
            continue
        labels, n = ndimage.label(mask)
        if n <= 1:
            scores[name] = 0.0
            continue
        sizes = np.bincount(labels.ravel())[1:]
        islands = int((sizes >= min_island_px).sum())
        scores[name] = float(np.clip((islands - 1) / float(max(islands_for_max - 1, 1)), 0.0, 1.0))
    return scores


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def check_view_consistency(
    view_paths: Dict[str, Path],
    similarity_threshold: float = 0.85,
    depth_paths: Optional[Dict[str, Path]] = None,
    silhouette_paths: Optional[Dict[str, Path]] = None,
    view_angles: Optional[Dict[str, Tuple[float, float]]] = None,
    sigma_deg: float = 35.0,
    janus_threshold: float = 0.90,
    embed_size: int = 32,
) -> ConsistencyResult:
    """Hybrid multi-view inconsistency detector.

    Combines (max-fused) the available signals:
    angular consistency, Janus mirroring, depth-tear density, and silhouette
    fragmentation. The per-signal breakdown is exposed in
    ``result.signal_scores`` for ablation studies.

    ``view_angles`` maps view name -> (azimuth_deg, elevation_deg). When not
    given, angles are inferred from the view names (canonical names or dense
    ``view_NNN`` Fibonacci schedules); if inference fails, the legacy
    canonical-pair comparison is used.

    When ``depth_paths`` are provided they are preferred over the RGB views
    for the appearance embeddings: depth is shading/colour invariant and
    captures exactly the *shape* consistency this detector targets.
    """
    embed_source = depth_paths if depth_paths else view_paths
    embeddings, flipped = embed_views(embed_source, size=embed_size)
    if depth_paths and not embeddings:
        embeddings, flipped = embed_views(view_paths, size=embed_size)

    if view_angles is None:
        try:
            from renderer import infer_view_angles
            view_angles = infer_view_angles(embeddings.keys())
        except Exception:
            view_angles = None

    view_scores: Dict[str, float] = {name: 0.0 for name in embeddings}
    pair_scores: Dict[Tuple[str, str], float] = {}
    signal_scores: Dict[str, Dict[str, float]] = {}

    if view_angles:
        cons, pair_scores = angular_consistency_scores(
            embeddings, view_angles,
            sigma_deg=sigma_deg,
            similarity_threshold=similarity_threshold,
        )
        signal_scores["consistency"] = cons

        jan = janus_scores(
            embeddings, flipped, view_angles,
            sim_threshold=janus_threshold,
        )
        signal_scores["janus"] = jan
    else:
        # Legacy fallback: fixed canonical opposite pairs.
        cons = {name: 0.0 for name in embeddings}
        for a, b in DEFAULT_PAIRS:
            if a not in embeddings or b not in embeddings:
                continue
            sim = _cosine(embeddings[a], embeddings[b])
            pair_scores[(a, b)] = sim
            if sim < similarity_threshold:
                severity = min(1.0, max(0.0, 1.0 - sim))
                cons[a] = max(cons[a], severity)
                cons[b] = max(cons[b], severity)
        signal_scores["consistency"] = cons

    if depth_paths:
        signal_scores["depth_edges"] = depth_edge_scores(depth_paths)
    if silhouette_paths:
        signal_scores["fragmentation"] = silhouette_fragment_scores(silhouette_paths)

    for sig in signal_scores.values():
        for name, sev in sig.items():
            if name in view_scores:
                view_scores[name] = max(view_scores[name], float(sev))
            else:
                view_scores[name] = float(sev)

    return ConsistencyResult(
        view_scores=view_scores,
        pair_scores=pair_scores,
        signal_scores=signal_scores,
    )
