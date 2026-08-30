"""Critic module for AGD pipeline — v2.

Provides a heuristic critic and a learned GNN critic (torch-geometric). Both
score per-vertex anomaly from the same four features (see
:func:`compute_vertex_features`); the GNN is trained by ``src/gnn_train.py``
to regress the heuristic critic's score through graph message-passing
instead of a fixed linear blend.

Upgrades over v1
----------------
The heuristic critic now combines **four** per-vertex anomaly features
instead of two:

1. *Degree anomaly*    — z-score of vertex valence (irregular connectivity).
2. *Edge-length anomaly* — z-score of mean incident edge length (stretched /
   collapsed neighbourhoods).
3. *Curvature anomaly*  — deviation of the vertex normal from the mean
   neighbour normal (spikes, creases, self-intersecting sheets).
4. *Floater score*      — vertices on small disconnected components score
   close to 1 (floating-blob hallucinations), computed with
   ``scipy.sparse.csgraph`` (fast on large meshes).

Feature weights are configurable through :class:`CriticConfig`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import trimesh


@dataclass
class CriticConfig:
    use_gnn: bool = False
    gnn_checkpoint: Optional[str] = None
    seed: int = 42

    # Heuristic feature weights (normalised internally)
    w_degree: float = 0.15
    w_edge_len: float = 0.15
    w_curvature: float = 0.35
    w_component: float = 0.35


class HeuristicCritic:
    def __init__(self, config: Optional[CriticConfig] = None) -> None:
        self.config = config or CriticConfig()

    def score(self, mesh: trimesh.Trimesh) -> np.ndarray:
        features = compute_vertex_features(mesh)
        if features.shape[0] == 0:
            return np.zeros((0,), dtype=float)

        cfg = self.config
        weights = np.array(
            [cfg.w_degree, cfg.w_edge_len, cfg.w_curvature, cfg.w_component], dtype=float
        )
        total_w = float(weights.sum())
        if total_w <= 0:
            total_w = 1.0
        score = features.astype(float) @ weights / total_w
        return np.clip(score, 0.0, 1.0)


class GnnCritic:
    """Learned critic: same four per-vertex features as :class:`HeuristicCritic`
    (see :func:`compute_vertex_features`), combined through two rounds of
    graph message-passing instead of a fixed linear blend. Trained by
    ``src/gnn_train.py`` to regress the heuristic critic's score; see
    ``gnn_critic_report.json`` (written alongside the checkpoint) for
    validation metrics.
    """

    def __init__(self, checkpoint: Optional[str] = None, seed: int = 42) -> None:
        import torch
        from torch_geometric.nn import GCNConv

        torch.manual_seed(seed)
        self.torch = torch
        self.GCNConv = GCNConv
        self.model = _SimpleGCN(in_channels=NUM_VERTEX_FEATURES)
        if checkpoint:
            state = torch.load(checkpoint, map_location="cpu")
            self.model.load_state_dict(state)
        self.model.eval()

    def score(self, mesh: trimesh.Trimesh) -> np.ndarray:
        torch = self.torch
        features = compute_vertex_features(mesh)
        if features.shape[0] == 0:
            return np.zeros((0,), dtype=float)

        edge_index = build_edge_index(mesh)
        x_t = torch.from_numpy(features)
        edge_t = torch.from_numpy(edge_index)
        with torch.no_grad():
            out = self.model(x_t, edge_t)
            score = torch.sigmoid(out).squeeze(-1).cpu().numpy()
        return np.clip(score, 0.0, 1.0)


class _SimpleGCN:
    def __init__(self, in_channels: int = 4, hidden_channels: int = 16) -> None:
        import torch
        from torch_geometric.nn import GCNConv

        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, 1)
        self.torch = torch

    def eval(self) -> None:
        return None

    def __call__(self, x, edge_index):
        torch = self.torch
        x = self.conv1(x, edge_index)
        x = torch.relu(x)
        x = self.conv2(x, edge_index)
        return x

    def state_dict(self):
        return {
            "conv1": self.conv1.state_dict(),
            "conv2": self.conv2.state_dict(),
        }

    def load_state_dict(self, state) -> None:
        if "conv1" in state:
            self.conv1.load_state_dict(state["conv1"])
            self.conv2.load_state_dict(state["conv2"])


def build_critic(config: CriticConfig):
    if config.use_gnn:
        try:
            return GnnCritic(checkpoint=config.gnn_checkpoint, seed=config.seed)
        except Exception:
            # Fallback to heuristic critic if torch-geometric is unavailable.
            return HeuristicCritic(config)
    return HeuristicCritic(config)


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------

#: Ordered feature names produced by :func:`compute_vertex_features`. The GNN
#: critic's input dimension is tied to this so both critics score the exact
#: same evidence per vertex.
FEATURE_NAMES = ("degree", "edge_length", "curvature", "component")
NUM_VERTEX_FEATURES = len(FEATURE_NAMES)


def compute_vertex_features(mesh: trimesh.Trimesh) -> np.ndarray:
    """Per-vertex anomaly features, shape ``(num_vertices, 4)``, each in [0, 1].

    Columns follow :data:`FEATURE_NAMES`: degree anomaly, edge-length
    anomaly, curvature anomaly, floater/component anomaly. Shared by
    :class:`HeuristicCritic` (fixed linear blend) and :class:`GnnCritic`
    (learned, graph-aware combination) so the GNN's job is a better
    *combination* of the same signal, not different signal.
    """
    vertices = mesh.vertices
    num_vertices = vertices.shape[0]
    if num_vertices == 0:
        return np.zeros((0, NUM_VERTEX_FEATURES), dtype=np.float32)

    degrees = mesh.vertex_degree
    deg_score = _sigmoid(np.abs(_zscore(degrees)))

    edges = mesh.edges_unique
    if len(edges) == 0:
        len_score = np.zeros((num_vertices,), dtype=float)
    else:
        lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
        mean_len = _accumulate_mean(lengths, edges, num_vertices)
        len_score = _sigmoid(np.abs(_zscore(mean_len)))

    curv_score = _curvature_anomaly(mesh)
    comp_score = _component_anomaly(mesh, edges)

    return np.stack([deg_score, len_score, curv_score, comp_score], axis=1).astype(np.float32)


def build_edge_index(mesh: trimesh.Trimesh) -> np.ndarray:
    """Undirected edge list as a ``(2, 2*E)`` array (both directions), the
    ``edge_index`` format PyTorch Geometric expects."""
    edges = mesh.edges_unique
    if len(edges) == 0:
        return np.zeros((2, 0), dtype=np.int64)
    edge_index = np.stack([edges[:, 0], edges[:, 1]], axis=0)
    return np.concatenate([edge_index, edge_index[[1, 0], :]], axis=1).astype(np.int64)


def _curvature_anomaly(mesh: trimesh.Trimesh) -> np.ndarray:
    """Per-vertex normal deviation from the mean 1-ring neighbour normal.

    Returns values in [0, 1]: 0 for locally flat/smooth surfaces, towards 1
    for spikes, folds, and interpenetrating sheets.
    """
    num_vertices = mesh.vertices.shape[0]
    edges = mesh.edges_unique
    if len(edges) == 0:
        return np.zeros((num_vertices,), dtype=float)

    try:
        normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    except Exception:
        return np.zeros((num_vertices,), dtype=float)

    from scipy.sparse import csr_matrix

    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.ones(len(rows), dtype=np.float64)
    A = csr_matrix((data, (rows, cols)), shape=(num_vertices, num_vertices))

    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    mean_nbr = A.dot(normals) / deg[:, None]
    mean_norms = np.linalg.norm(mean_nbr, axis=1)
    mean_nbr = mean_nbr / np.maximum(mean_norms, 1e-12)[:, None]

    cos_dev = np.einsum("ij,ij->i", normals, mean_nbr)
    # 1 - cos in [0, 2]; clip to [0, 1] (cos < 0 == already maximal anomaly)
    return np.clip(1.0 - cos_dev, 0.0, 1.0)


def _component_anomaly(mesh: trimesh.Trimesh, edges: np.ndarray) -> np.ndarray:
    """Score each vertex by how small its connected component is.

    Vertices on the dominant component get 0; vertices on tiny floating
    fragments approach 1.
    """
    num_vertices = mesh.vertices.shape[0]
    if len(edges) == 0:
        return np.ones((num_vertices,), dtype=float)

    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    data = np.ones(len(edges), dtype=np.float64)
    A = csr_matrix((data, (edges[:, 0], edges[:, 1])), shape=(num_vertices, num_vertices))
    n_comp, labels = connected_components(A, directed=False)
    if n_comp <= 1:
        return np.zeros((num_vertices,), dtype=float)

    sizes = np.bincount(labels, minlength=n_comp).astype(np.float64)
    largest = float(sizes.max())
    rel = sizes[labels] / max(largest, 1.0)
    return np.clip(1.0 - rel, 0.0, 1.0)


def _zscore(values: np.ndarray) -> np.ndarray:
    mean = float(np.mean(values))
    std = float(np.std(values))
    if std == 0.0:
        return np.zeros_like(values, dtype=float)
    return (values - mean) / std


def _accumulate_mean(lengths: np.ndarray, edges: np.ndarray, num_vertices: int) -> np.ndarray:
    """Vectorised scatter-add — avoids Python loop and OOM on large meshes."""
    sums = np.zeros((num_vertices,), dtype=float)
    counts = np.zeros((num_vertices,), dtype=float)
    if len(edges) == 0:
        return sums
    np.add.at(sums, edges[:, 0], lengths)
    np.add.at(sums, edges[:, 1], lengths)
    np.add.at(counts, edges[:, 0], 1.0)
    np.add.at(counts, edges[:, 1], 1.0)
    counts[counts == 0.0] = 1.0
    return sums / counts


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))
