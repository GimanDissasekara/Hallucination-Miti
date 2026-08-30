"""Build a critic-training corpus from ModelNet10.

ModelNet10 ships only *clean* CAD meshes, so the heuristic critic scores
almost every vertex ~0 — a GNN trained on that alone just learns to output
zero. This script samples ModelNet10 and, for each sampled mesh, writes the
clean mesh plus one or more *corrupted* copies that inject exactly the
hallucination patterns the critic's four features detect:

* ``spike``   — Gaussian jitter on a random vertex patch (curvature +
  edge-length anomaly).
* ``hole``    — delete a random face patch (degree / boundary anomaly).
* ``floater`` — append a small disconnected blob far from the surface
  (component/floater anomaly).

Output is written as ``.ply`` into ``--out-dir`` (flat), ready for
``src/gnn_train.py --input-dir <out-dir>``. Clean and corrupted meshes carry
``_clean`` / ``_<corruption>`` suffixes so you can eyeball the split.

Runs on CPU with the project ``.venv``; no GPU needed.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import trimesh


def _sample_paths(modelnet_dir: Path, per_class: int, split: str, seed: int):
    rng = random.Random(seed)
    selected = []
    for class_dir in sorted(p for p in modelnet_dir.iterdir() if p.is_dir()):
        split_dir = class_dir / split
        if not split_dir.exists():
            continue
        meshes = sorted(split_dir.glob("*.off"))
        rng.shuffle(meshes)
        selected.extend(meshes[:per_class])
    return selected


def _load(path: Path):
    mesh = trimesh.load(path, force="mesh", process=False)
    if isinstance(mesh, trimesh.Scene):
        geoms = list(mesh.geometry.values())
        mesh = trimesh.util.concatenate(geoms) if geoms else None
    if mesh is None or mesh.vertices.shape[0] == 0 or mesh.faces.shape[0] == 0:
        return None
    return mesh


def _normalize(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Center at origin and scale to unit bounding-box diagonal so corruption
    magnitudes (below) mean the same thing across wildly different CAD scales."""
    mesh = mesh.copy()
    mesh.vertices -= mesh.vertices.mean(axis=0)
    diag = float(np.linalg.norm(mesh.extents))
    if diag > 1e-9:
        mesh.vertices /= diag
    return mesh


def corrupt_spike(mesh: trimesh.Trimesh, rng: np.random.Generator) -> trimesh.Trimesh:
    m = mesh.copy()
    n = m.vertices.shape[0]
    k = max(1, int(0.02 * n))
    idx = rng.choice(n, size=k, replace=False)
    m.vertices[idx] += rng.normal(scale=0.08, size=(k, 3))
    return m


def corrupt_hole(mesh: trimesh.Trimesh, rng: np.random.Generator) -> trimesh.Trimesh:
    m = mesh.copy()
    f = m.faces.shape[0]
    if f < 20:
        return corrupt_spike(m, rng)
    seed_face = int(rng.integers(f))
    centroid = m.triangles_center[seed_face]
    dist = np.linalg.norm(m.triangles_center - centroid, axis=1)
    drop = set(np.argsort(dist)[: max(1, int(0.08 * f))].tolist())
    keep = np.array([i for i in range(f) if i not in drop])
    m.update_faces(keep)
    m.remove_unreferenced_vertices()
    if m.vertices.shape[0] == 0 or m.faces.shape[0] == 0:
        return corrupt_spike(mesh, rng)
    return m


def corrupt_floater(mesh: trimesh.Trimesh, rng: np.random.Generator) -> trimesh.Trimesh:
    blob = trimesh.creation.icosphere(subdivisions=1, radius=0.05)
    offset = rng.uniform(-0.6, 0.6, size=3)
    offset += 0.4 * np.sign(offset + 1e-9)  # push it clear of the surface
    blob.vertices += offset
    return trimesh.util.concatenate([mesh.copy(), blob])


CORRUPTIONS = {"spike": corrupt_spike, "hole": corrupt_hole, "floater": corrupt_floater}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build clean+corrupted critic corpus from ModelNet10")
    ap.add_argument("--modelnet-dir", default="Data set/ModelNet10")
    ap.add_argument("--out-dir", default="critic_dataset")
    ap.add_argument("--per-class", type=int, default=20, help="Meshes sampled per class")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--corruptions-per-mesh", type=int, default=1,
                    help="Random corruptions emitted per clean mesh")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    modelnet_dir = Path(args.modelnet_dir)
    if not modelnet_dir.exists():
        raise SystemExit(f"ModelNet dir not found: {modelnet_dir}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    corruption_names = list(CORRUPTIONS)

    paths = _sample_paths(modelnet_dir, args.per_class, args.split, args.seed)
    print(f"Sampled {len(paths)} clean mesh(es) from {modelnet_dir} [{args.split}]")

    n_clean = n_corrupt = n_skip = 0
    for path in paths:
        try:
            mesh = _load(path)
        except Exception as exc:
            print(f"  [SKIP] {path.name}: {exc}")
            n_skip += 1
            continue
        if mesh is None:
            n_skip += 1
            continue
        mesh = _normalize(mesh)

        stem = path.stem
        mesh.export(out_dir / f"{stem}_clean.ply")
        n_clean += 1

        for _ in range(args.corruptions_per_mesh):
            name = corruption_names[int(rng.integers(len(corruption_names)))]
            try:
                cm = CORRUPTIONS[name](mesh, rng)
                cm.export(out_dir / f"{stem}_{name}.ply")
                n_corrupt += 1
            except Exception as exc:
                print(f"  [warn] {stem} {name} corruption failed: {exc}")

    print(f"\nDone. clean={n_clean}  corrupted={n_corrupt}  skipped={n_skip}")
    print(f"Corpus -> {out_dir.resolve()}")
    print(f"\nNext:\n  ./.venv/Scripts/python.exe src/gnn_train.py --input-dir {out_dir} "
          f"--output gnn_critic.pt --report gnn_critic_report.json")


if __name__ == "__main__":
    main()
