"""Optimization module for AGD mesh refinement — v2.

Upgrades over v1
----------------
* **Cotangent-weighted Laplacian** (``use_cotangent=True``) — area/angle-aware
  smoothing that preserves shape detail far better than the uniform Laplacian
  on irregular triangulations.
* **Adaptive learning-rate decay** (``lr_decay``) with an early-exit tolerance
  (``lr_tol``) so refinement stops once steps become insignificant.
* **Hard displacement clamping** (``clamp_fraction``) — per-step vertex
  displacement is clamped to a fraction of the bounding-box diagonal,
  preventing vertex explosions on meshes with degenerate connectivity.
* **Floater removal** (``remove_small_components``) — drops small disconnected
  fragments (a dominant class of 3D hallucination) *topologically*, which is
  the only way to actually reduce component/genus-driven hallucination scores
  (positional smoothing cannot change topology).
* Sparse operators are built **once per call** and reused across iterations
  instead of being rebuilt every step.
"""

from __future__ import annotations

import logging

import numpy as np
import trimesh
from scipy.sparse import csr_matrix

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sparse operator construction (built once, reused across iterations)
# ---------------------------------------------------------------------------

def build_adjacency(neighbors: list, n: int) -> csr_matrix | None:
    """Build a sparse vertex adjacency matrix from a neighbor list."""
    rows, cols = [], []
    for i, nbrs in enumerate(neighbors):
        for j in nbrs:
            rows.append(i)
            cols.append(j)
    if not rows:
        return None
    data = np.ones(len(rows), dtype=np.float64)
    return csr_matrix((data, (rows, cols)), shape=(n, n))


def build_cotangent_weights(vertices: np.ndarray, faces: np.ndarray) -> csr_matrix | None:
    """Build the (symmetric, non-negative) cotangent weight matrix W.

    For each triangle (i, j, k) the edge (i, j) receives weight
    ``0.5 * cot(angle at k)`` (and analogously for the other two edges).
    Negative cotangents (obtuse triangles) are clamped to zero for numerical
    stability — the standard "clamped cotan" scheme.
    """
    if len(faces) == 0:
        return None

    v = vertices
    i, j, k = faces[:, 0], faces[:, 1], faces[:, 2]

    def _cot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        cross = np.cross(a, b)
        cross_norm = np.linalg.norm(cross, axis=1)
        dot = np.einsum("ij,ij->i", a, b)
        return dot / np.maximum(cross_norm, 1e-12)

    cot_k = _cot(v[i] - v[k], v[j] - v[k])   # weight for edge (i, j)
    cot_i = _cot(v[j] - v[i], v[k] - v[i])   # weight for edge (j, k)
    cot_j = _cot(v[k] - v[j], v[i] - v[j])   # weight for edge (k, i)

    rows = np.concatenate([i, j, j, k, k, i])
    cols = np.concatenate([j, i, k, j, i, k])
    w = 0.5 * np.concatenate([cot_k, cot_k, cot_i, cot_i, cot_j, cot_j])
    w = np.clip(w, 0.0, None)

    n = vertices.shape[0]
    return csr_matrix((w, (rows, cols)), shape=(n, n))


def laplacian_displacement(vertices: np.ndarray, W: csr_matrix) -> np.ndarray:
    """Return v_i - weighted_mean(neighbors(i)) for a (possibly weighted) adjacency W."""
    deg = np.asarray(W.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    mean_nbr = W.dot(vertices) / deg[:, None]
    return vertices - mean_nbr


def _uniform_laplacian(vertices: np.ndarray, neighbors: list) -> np.ndarray:
    """Backward-compatible helper: uniform Laplacian from a neighbor list."""
    A = build_adjacency(neighbors, vertices.shape[0])
    if A is None:
        return np.zeros_like(vertices)
    return laplacian_displacement(vertices, A)


# ---------------------------------------------------------------------------
# Topology correction: floater removal
# ---------------------------------------------------------------------------

def remove_small_components(
    mesh: trimesh.Trimesh,
    min_face_fraction: float = 0.01,
) -> trimesh.Trimesh:
    """Remove disconnected components smaller than ``min_face_fraction`` of faces.

    Floating fragments ("floaters") are one of the most common text-to-3D
    hallucinations. They cannot be fixed by vertex smoothing because they are
    a *topological* defect — this removes them outright, directly reducing the
    component penalty of the hallucination score.

    The largest component is always kept, even if every component is small.
    Returns a new mesh (the input is not modified) or the input itself when
    nothing needs removing.
    """
    if mesh.faces.shape[0] == 0:
        return mesh

    face_groups = trimesh.graph.connected_components(
        mesh.face_adjacency,
        nodes=np.arange(len(mesh.faces)),
        min_len=1,
    )
    if len(face_groups) <= 1:
        return mesh

    total = len(mesh.faces)
    min_faces = max(1, int(min_face_fraction * total))
    keep = np.zeros(total, dtype=bool)
    largest = max(face_groups, key=len)
    for group in face_groups:
        if len(group) >= min_faces:
            keep[group] = True
    keep[largest] = True

    if keep.all():
        return mesh

    cleaned = mesh.copy()
    cleaned.update_faces(keep)
    cleaned.remove_unreferenced_vertices()
    logger.info(
        "Floater removal: %d components -> kept %d faces of %d (min %d faces).",
        len(face_groups), int(keep.sum()), total, min_faces,
    )
    return cleaned


# ---------------------------------------------------------------------------
# Grounded refinement
# ---------------------------------------------------------------------------

def refine_mesh(
    mesh: trimesh.Trimesh,
    weights: np.ndarray,
    iterations: int = 10,
    lr: float = 0.15,
    lambda_geo: float = 0.7,
    lambda_distill: float = 0.3,
    use_cotangent: bool = False,
    lr_decay: float = 1.0,
    lr_tol: float = 0.0,
    clamp_fraction: float = 0.0,
    anchor: np.ndarray | None = None,
) -> trimesh.Trimesh:
    """Refine vertex positions with a grounded anchored-Laplacian energy.

    Update rule per iteration::

        v <- v - lr_t * (lambda_geo * Lap(v) + lambda_distill * (v - anchor)) * w
        lr_{t+1} = lr_t * lr_decay

    Parameters
    ----------
    weights        : (V,) per-vertex weights in [0, 1] from the grounding stage.
    use_cotangent  : Use the cotangent-weighted Laplacian (area-aware) instead
                     of the uniform one. Weights are computed once on the input
                     geometry and reused across iterations.
    lr_decay       : Multiplicative learning-rate decay per iteration (1.0 = off).
    lr_tol         : Stop early once the decayed lr falls below this value.
    clamp_fraction : If > 0, clamp each iteration's per-vertex displacement to
                     ``clamp_fraction * bounding_box_diagonal``.
    anchor         : Optional explicit anchor vertices; defaults to the input
                     positions (used by the iterative loop to keep a persistent
                     anchor across outer iterations).
    """
    if mesh.vertices.shape[0] == 0:
        return mesh

    vertices = mesh.vertices.astype(np.float64)
    if anchor is None:
        anchor = vertices.copy()
    else:
        anchor = anchor.astype(np.float64)
        if anchor.shape != vertices.shape:
            anchor = vertices.copy()

    w = np.clip(weights, 0.0, 1.0).reshape(-1, 1).astype(np.float64)

    # Build smoothing operator once.
    if use_cotangent:
        W = build_cotangent_weights(vertices, mesh.faces)
        if W is None:
            W = build_adjacency(mesh.vertex_neighbors, vertices.shape[0])
    else:
        W = build_adjacency(mesh.vertex_neighbors, vertices.shape[0])
    if W is None:
        return mesh

    max_step = 0.0
    if clamp_fraction > 0.0:
        diag = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
        max_step = clamp_fraction * max(diag, 1e-12)

    current_lr = float(lr)
    for _ in range(int(max(1, iterations))):
        if lr_tol > 0.0 and current_lr < lr_tol:
            break
        lap = laplacian_displacement(vertices, W)
        distill = vertices - anchor
        step = current_lr * ((lambda_geo * lap) + (lambda_distill * distill)) * w

        if max_step > 0.0:
            norms = np.linalg.norm(step, axis=1, keepdims=True)
            factor = np.minimum(1.0, max_step / np.maximum(norms, 1e-12))
            step = step * factor

        vertices = vertices - step
        current_lr *= lr_decay

    mesh.vertices = vertices
    return mesh


def taubin_smooth(
    mesh: trimesh.Trimesh,
    weights: np.ndarray,
    iterations: int = 10,
    lamb: float = 0.5,
    mu: float = -0.53,
) -> trimesh.Trimesh:
    """Weighted Taubin (λ|μ) smoothing — smooths without volume shrinkage.

    Alternates a positive (shrinking) and negative (inflating) Laplacian step.
    Useful as a non-shrinking alternative to the anchored Laplacian when the
    grounded region covers most of the mesh.
    """
    if mesh.vertices.shape[0] == 0:
        return mesh

    vertices = mesh.vertices.astype(np.float64)
    A = build_adjacency(mesh.vertex_neighbors, vertices.shape[0])
    if A is None:
        return mesh

    w = np.clip(weights, 0.0, 1.0).reshape(-1, 1).astype(np.float64)
    for _ in range(int(max(1, iterations))):
        vertices = vertices - lamb * laplacian_displacement(vertices, A) * w
        vertices = vertices - mu * laplacian_displacement(vertices, A) * w

    mesh.vertices = vertices
    return mesh
