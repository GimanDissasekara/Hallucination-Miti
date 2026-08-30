"""Train the GNN critic to reproduce the heuristic critic's per-vertex score.

The heuristic critic (`HeuristicCritic`) scores each vertex from four local
features (degree, edge-length, curvature, floater/component anomaly — see
`compute_vertex_features` in critic.py) combined through a *fixed linear
blend*, independent of neighbouring vertices beyond what's already baked
into those features. The GNN critic consumes the exact same four features
but combines them through two rounds of graph message-passing, so a
vertex's score also depends on its neighbours' raw signals — this gives
sharper, spatially-coherent localisation of anomalous regions (a whole
hallucinated blob scores together) instead of independent per-vertex
verdicts.

There is no ground-truth hallucination mask, so the heuristic critic's
continuous score is the only available supervision: the GNN is trained by
regression (MSE) against it. Validation is held out per-mesh (not
per-vertex, to avoid leaking a mesh's own geometry between train and val).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import trimesh
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data

from critic import (
    HeuristicCritic,
    NUM_VERTEX_FEATURES,
    _SimpleGCN,
    build_edge_index,
    compute_vertex_features,
)

SUPPORTED_EXTS = {".obj", ".ply", ".stl", ".off"}


def iter_mesh_paths(input_dirs: List[Path]) -> List[Path]:
    paths: List[Path] = []
    for input_dir in input_dirs:
        if not input_dir.exists():
            continue
        for path in sorted(input_dir.rglob("*")):
            if path.suffix.lower() in SUPPORTED_EXTS:
                paths.append(path)
    return paths


def mesh_to_data(mesh: trimesh.Trimesh, target: np.ndarray) -> Data:
    features = compute_vertex_features(mesh)
    edge_index = build_edge_index(mesh)
    return Data(
        x=torch.from_numpy(features),
        edge_index=torch.from_numpy(edge_index),
        y=torch.from_numpy(target.astype(np.float32)),
    )


def _load_mesh(path: Path):
    mesh = trimesh.load(path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        geoms = [g for g in mesh.geometry.values()]
        if not geoms:
            return None
        mesh = trimesh.util.concatenate(geoms)
    return mesh


def _load_examples(paths: List[Path], max_vertices: int) -> List[Tuple[Path, Data]]:
    """Load meshes, compute heuristic pseudo-targets, and build graphs.

    Meshes above ``max_vertices`` are skipped — training runs on CPU and a
    GCNConv forward/backward pass over a million-vertex graph is not worth
    the wait for a handful of extra training examples.
    """
    critic = HeuristicCritic()
    examples: List[Tuple[Path, Data]] = []
    for path in paths:
        try:
            mesh = _load_mesh(path)
        except Exception as exc:
            print(f"  [SKIP] {path.name}: failed to load ({exc})")
            continue
        if mesh is None or mesh.vertices.shape[0] == 0:
            print(f"  [SKIP] {path.name}: no geometry")
            continue
        if mesh.vertices.shape[0] > max_vertices:
            print(f"  [SKIP] {path.name}: {mesh.vertices.shape[0]:,} vertices > {max_vertices:,}")
            continue

        target = critic.score(mesh)
        examples.append((path, mesh_to_data(mesh, target)))
        print(
            f"  [OK]   {path.name}: {mesh.vertices.shape[0]:,} vertices, "
            f"mean heuristic score={float(target.mean()):.3f}"
        )
    return examples


def _model_parameters(model: _SimpleGCN):
    params = []
    params.extend(model.conv1.parameters())
    params.extend(model.conv2.parameters())
    return params


@torch.no_grad()
def _evaluate(model: _SimpleGCN, examples: List[Tuple[Path, Data]]) -> Tuple[float, List[dict]]:
    """Mean MSE plus per-mesh MSE / MAE / Pearson-r against the heuristic score."""
    model.eval()
    loss_fn = torch.nn.MSELoss()
    per_mesh = []
    total = 0.0
    for path, data in examples:
        out = torch.sigmoid(model(data.x, data.edge_index)).squeeze(-1)
        loss = float(loss_fn(out, data.y))
        total += loss

        pred = out.numpy()
        target = data.y.numpy()
        mae = float(np.mean(np.abs(pred - target)))
        if pred.std() > 1e-8 and target.std() > 1e-8:
            corr = float(np.corrcoef(pred, target)[0, 1])
        else:
            corr = float("nan")
        per_mesh.append({"mesh": path.name, "mse": loss, "mae": mae, "pearson_r": corr})

    mean_loss = total / len(examples) if examples else float("nan")
    return mean_loss, per_mesh


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train GNN critic to regress the heuristic critic's per-vertex score"
    )
    parser.add_argument("--input-dir", nargs="+", default=["3d_samples", "generated_meshes"],
                         help="Folder(s) with mesh files (recursed)")
    parser.add_argument("--output", default="gnn_critic.pt", help="Checkpoint output path (best val MSE)")
    parser.add_argument("--report", default="gnn_critic_report.json", help="Validation report output path")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.25)
    parser.add_argument("--max-vertices", type=int, default=100_000,
                         help="Skip meshes larger than this (CPU training cost)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    input_dirs = [Path(d) for d in args.input_dir]
    paths = iter_mesh_paths(input_dirs)
    if not paths:
        raise SystemExit(f"No meshes found in {input_dirs}")

    print(f"Found {len(paths)} candidate mesh(es); computing heuristic targets...")
    examples = _load_examples(paths, args.max_vertices)
    if len(examples) < 2:
        raise SystemExit(
            f"Only {len(examples)} usable mesh(es) after filtering — need at least 2 for a train/val split"
        )

    random.shuffle(examples)
    n_val = min(max(1, round(len(examples) * args.val_fraction)), len(examples) - 1)
    val_examples = examples[:n_val]
    train_examples = examples[n_val:]
    print(f"Train meshes ({len(train_examples)}): {[p.name for p, _ in train_examples]}")
    print(f"Val meshes   ({len(val_examples)}): {[p.name for p, _ in val_examples]}")

    loader = DataLoader([d for _, d in train_examples], batch_size=1, shuffle=True)

    model = _SimpleGCN(in_channels=NUM_VERTEX_FEATURES)
    optimizer = torch.optim.Adam(_model_parameters(model), lr=args.lr)
    loss_fn = torch.nn.MSELoss()

    best_val = float("inf")
    best_state = None
    history = []
    t0 = time.perf_counter()

    for epoch in range(args.epochs):
        total = 0.0
        for batch in loader:
            optimizer.zero_grad()
            out = torch.sigmoid(model(batch.x, batch.edge_index)).squeeze(-1)
            loss = loss_fn(out, batch.y)
            loss.backward()
            optimizer.step()
            total += float(loss)
        train_loss = total / len(loader)

        val_loss, _ = _evaluate(model, val_examples)
        history.append({"epoch": epoch + 1, "train_mse": train_loss, "val_mse": val_loss})
        print(f"epoch {epoch + 1}/{args.epochs}  train_mse={train_loss:.4f}  val_mse={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            best_state = model.state_dict()

    elapsed = time.perf_counter() - t0

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), args.output)
    print(f"\nSaved best checkpoint (val_mse={best_val:.4f}) -> {args.output}")

    _, val_detail = _evaluate(model, val_examples)
    _, train_detail = _evaluate(model, train_examples)

    report = {
        "config": {**vars(args), "input_dir": [str(d) for d in input_dirs]},
        "num_train_meshes": len(train_examples),
        "num_val_meshes": len(val_examples),
        "best_val_mse": best_val,
        "elapsed_s": round(elapsed, 1),
        "history": history,
        "val_detail": val_detail,
        "train_detail": train_detail,
    }
    Path(args.report).write_text(json.dumps(report, indent=2))
    print(f"Saved validation report -> {args.report}")

    val_mae = [d["mae"] for d in val_detail]
    val_corr = [d["pearson_r"] for d in val_detail if not np.isnan(d["pearson_r"])]
    print(
        f"Validation ({len(val_examples)} held-out mesh(es) vs. heuristic critic): "
        f"mean MAE={float(np.mean(val_mae)):.4f}  "
        f"mean Pearson r={float(np.mean(val_corr)) if val_corr else float('nan'):.4f}"
    )


if __name__ == "__main__":
    main()
