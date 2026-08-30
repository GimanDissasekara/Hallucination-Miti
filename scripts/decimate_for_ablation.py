"""Decimate the ablation input meshes to a tractable face budget.

The generated meshes are ~150k faces, and the evaluation renders six views per
loop iteration on a CPU rasteriser, so full-resolution meshes make the ablation
take hours. The pipeline's own detectors already cluster-decimate anything over
40k faces before rendering, so evaluating at ~40k changes nothing about what is
measured while making the study runnable. Topology (components, genus, holes) is
preserved by quadric decimation, which is exactly what the repair conditions act
on.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import trimesh


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--target-faces", type=int, default=40_000)
    args = ap.parse_args()

    src_dir, out_dir = Path(args.input_dir), Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for p in sorted(src_dir.glob("*.obj")):
        m = trimesh.load(p, process=False)
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate([g for g in m.geometry.values()])
        n0 = len(m.faces)
        if n0 > args.target_faces:
            try:
                m = m.simplify_quadric_decimation(face_count=args.target_faces)
            except Exception as exc:
                print(f"  {p.name}: decimation failed ({exc}); keeping full res")
        out = out_dir / p.name
        m.export(out)
        print(f"  {p.name}: {n0:,} -> {len(m.faces):,} faces")

    print(f"\nWrote decimated meshes to {out_dir}")


if __name__ == "__main__":
    main()
