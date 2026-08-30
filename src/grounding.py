"""Grounding module — maps detection signals to spatial vertex weights. v2.

Upgrades over v1
----------------
* **Projection-based grounding** (`project_view_scores_to_vertices`) — every
  view severity is splatted onto the vertices actually *visible* from that
  camera, using normal-facing tests plus a coarse z-buffer for occlusion.
  Works with arbitrary dense view schedules (Fibonacci / grid), unlike the
  legacy 6-direction quantile mapping.
* **Sparse mask expansion** — `_expand_mask` now uses one sparse mat-vec per
  hop instead of nested Python loops (orders of magnitude faster on large
  meshes).
* `map_views_to_vertex_bias` accepts ``view_angles`` so dense scan views are
  no longer silently ignored; canonical names keep working unchanged.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import trimesh
from scipy.sparse import csr_matrix


def build_region_weights(
    mesh: trimesh.Trimesh,
    scores: np.ndarray,
    top_fraction: float = 0.1,
    min_weight: float = 0.1,
    max_weight: float = 1.0,
    expand_hops: int = 1,
    global_bias: float = 0.0,
    bias_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Convert per-vertex anomaly scores (+ optional view bias) into weights."""
    num_vertices = mesh.vertices.shape[0]
    if num_vertices == 0:
        return np.zeros((0,), dtype=float)

    scores = np.clip(scores, 0.0, 1.0)
    k = max(1, int(top_fraction * num_vertices))
    threshold = np.partition(scores, -k)[-k]
    mask = scores >= threshold

    if expand_hops > 0:
        mask = _expand_mask(mask, mesh.vertex_neighbors, expand_hops)

    weights = np.full((num_vertices,), min_weight, dtype=float)
    if mask.any():
        scaled = (scores - scores.min())
        if scaled.max() > 0:
            scaled /= scaled.max()
        weights[mask] = min_weight + scaled[mask] * (max_weight - min_weight)
    if global_bias > 0.0:
        weights = np.clip(weights + global_bias * (max_weight - min_weight), min_weight, max_weight)
    if bias_weights is not None and bias_weights.size:
        weights = np.maximum(weights, min_weight + bias_weights * (max_weight - min_weight))
    return weights


# ---------------------------------------------------------------------------
# View -> vertex mapping
# ---------------------------------------------------------------------------

def project_view_scores_to_vertices(
    mesh: trimesh.Trimesh,
    view_scores: Dict[str, float],
    view_angles: Dict[str, Tuple[float, float]],
    grid_size: int = 96,
    fov_deg: float = 45.0,
    camera_dist: float = 3.0,
    depth_eps: float = 0.02,
    smooth_hops: int = 1,
) -> np.ndarray:
    """Projection-based grounding: splat per-view severities onto the
    vertices visible from each camera.

    For every scored view the mesh vertices are projected with the *same*
    camera model the renderer uses. A vertex receives the view severity when
    it (a) faces the camera and (b) survives a coarse ``grid_size``² z-buffer
    occlusion test. The result is max-accumulated across views and optionally
    smoothed over ``smooth_hops`` rings to avoid speckle.

    Returns a (V,) bias array in [0, 1].
    """
    from renderer import _rotation_matrix

    num_vertices = mesh.vertices.shape[0]
    bias = np.zeros((num_vertices,), dtype=float)
    if num_vertices == 0:
        return bias

    # Normalise exactly like the renderer (centre + unit sphere).
    verts = mesh.vertices.astype(np.float64)
    centre = verts.mean(axis=0)
    verts = verts - centre
    scale = np.max(np.linalg.norm(verts, axis=1))
    if scale > 1e-9:
        verts = verts / scale

    try:
        normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    except Exception:
        normals = None

    f = (grid_size / 2.0) / np.tan(np.radians(fov_deg / 2.0))

    for view, score in view_scores.items():
        if score <= 0.0 or view not in view_angles:
            continue
        az, el = view_angles[view]
        R = _rotation_matrix(az, el)

        cam = verts @ R.T                      # (V, 3) camera space
        z_cam = camera_dist - cam[:, 2]        # positive = in front
        px = (f * cam[:, 0] / z_cam + grid_size / 2.0).astype(int)
        py = (-f * cam[:, 1] / z_cam + grid_size / 2.0).astype(int)

        in_bounds = (px >= 0) & (px < grid_size) & (py >= 0) & (py < grid_size) & (z_cam > 0)
        if normals is not None:
            facing = (normals @ R.T)[:, 2] > 0.0
            candidate = in_bounds & facing
        else:
            candidate = in_bounds
        if not candidate.any():
            continue

        idx = np.where(candidate)[0]
        cells = py[idx] * grid_size + px[idx]

        # Coarse z-buffer: nearest candidate vertex per grid cell.
        zbuf = np.full((grid_size * grid_size,), np.inf, dtype=np.float64)
        np.minimum.at(zbuf, cells, z_cam[idx])
        visible = idx[z_cam[idx] <= zbuf[cells] + depth_eps]

        bias[visible] = np.maximum(bias[visible], float(score))

    if smooth_hops > 0 and bias.any():
        A = _adjacency_matrix(mesh)
        if A is not None:
            deg = np.asarray(A.sum(axis=1)).ravel()
            deg[deg == 0] = 1.0
            for _ in range(smooth_hops):
                # Dilate-by-max style smoothing: keep peaks, spread support.
                spread = A.dot(bias) / deg
                bias = np.maximum(bias * 0.95, spread)

    return np.clip(bias, 0.0, 1.0)


def map_views_to_vertex_bias(
    mesh: trimesh.Trimesh,
    view_scores: Dict[str, float],
    view_extent: float = 0.3,
    normal_threshold: float = 0.2,
    view_angles: Optional[Dict[str, Tuple[float, float]]] = None,
) -> np.ndarray:
    """Coarse directional grounding (legacy method, kept for ablation).

    Each scored view contributes bias to vertices near the extreme extent in
    the camera direction whose normals face the camera. Directions are taken
    from ``view_angles`` when given, from canonical names otherwise, and
    inferred from dense ``view_NNN`` names as a last resort.
    """
    num_vertices = mesh.vertices.shape[0]
    if num_vertices == 0:
        return np.zeros((0,), dtype=float)

    canonical = {
        "front": np.array([0.0, 0.0, 1.0]),
        "back": np.array([0.0, 0.0, -1.0]),
        "left": np.array([-1.0, 0.0, 0.0]),
        "right": np.array([1.0, 0.0, 0.0]),
        "top": np.array([0.0, 1.0, 0.0]),
        "bottom": np.array([0.0, -1.0, 0.0]),
    }

    if view_angles is None:
        try:
            from renderer import infer_view_angles
            view_angles = infer_view_angles(view_scores.keys())
        except Exception:
            view_angles = None

    def _direction(view: str) -> Optional[np.ndarray]:
        if view in canonical:
            return canonical[view]
        if view_angles and view in view_angles:
            from renderer import view_direction
            return view_direction(*view_angles[view])
        return None

    center = mesh.bounds.mean(axis=0)
    normals = mesh.vertex_normals
    bias = np.zeros((num_vertices,), dtype=float)

    for view, score in view_scores.items():
        if score <= 0.0:
            continue
        direction = _direction(view)
        if direction is None:
            continue
        projection = (mesh.vertices - center) @ direction
        threshold = np.quantile(projection, 1.0 - view_extent)
        facing = (normals @ direction) >= normal_threshold
        mask = (projection >= threshold) & facing
        bias[mask] = np.maximum(bias[mask], score)

    return np.clip(bias, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _adjacency_matrix(mesh: trimesh.Trimesh) -> csr_matrix | None:
    edges = mesh.edges_unique
    n = mesh.vertices.shape[0]
    if len(edges) == 0 or n == 0:
        return None
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.ones(len(rows), dtype=np.float64)
    return csr_matrix((data, (rows, cols)), shape=(n, n))


def _expand_mask(mask: np.ndarray, neighbors: list[list[int]], hops: int) -> np.ndarray:
    """Expand a boolean vertex mask by N rings using sparse mat-vec products."""
    n = mask.shape[0]
    rows, cols = [], []
    for i, nbrs in enumerate(neighbors):
        for j in nbrs:
            rows.append(i)
            cols.append(j)
    if not rows:
        return mask

    data = np.ones(len(rows), dtype=np.float64)
    A = csr_matrix((data, (rows, cols)), shape=(n, n))

    current = mask.astype(np.float64)
    for _ in range(hops):
        current = np.maximum(current, A.dot(current))
    return current > 0.0
