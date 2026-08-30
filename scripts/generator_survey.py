"""Cross-generator defect survey (thesis Ch.7, Experiment C).

Scans every raw generated mesh already on disk under server/_jobs/*/, grouped
by which generator produced it (identified by the generator-specific input
filename each backend writes), and computes real topology and floater-mass
metrics with the same functions used throughout the rest of the pipeline
(src/discriminator.py's compute_topology). No numbers here are invented or
hand-entered; everything is measured from the actual mesh files.

Writes docs/reports/eval/generator_survey.csv (one row per mesh, for
inspection/reproduction) and docs/reports/eval/generator_survey_summary.txt
(the aggregate table), then regenerates thesis/latex/figures/fig_7_3_generator_survey.png
from that CSV via generate_thesis_figures.fig_generator_survey().

Run (EXP_06 root venv):
    .venv\\Scripts\\python.exe scripts\\generator_survey.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import trimesh

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
from discriminator import compute_topology  # noqa: E402

JOBS_DIR = _ROOT / "server" / "_jobs"
OUT_DIR = _ROOT / "docs" / "reports" / "eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Generator name -> the exact input-mesh filename that backend writes
# (server/app.py's job pipeline names the raw generated mesh this way).
GENERATOR_FILES = {
    "shape-e": "input_shape.obj",
    "tripo3d": "input_tripo.obj",
    "triposr": "input_triposr.obj",
}
GENERATOR_LABELS = {
    "shape-e": "Local feed-forward",
    "tripo3d": "Online commercial",
    "triposr": "Local single-image",
}


def floater_mass_pct(mesh: trimesh.Trimesh) -> float:
    """Percentage of surface area lying outside the largest connected
    component, i.e. the mass of disconnected floating fragments. Uses the
    same vertex-adjacency connectivity as discriminator.compute_topology,
    without mesh.split() (avoids its large-mesh deepcopy cost)."""
    import networkx as nx

    comps = list(nx.connected_components(mesh.vertex_adjacency_graph))
    if len(comps) <= 1:
        return 0.0
    vert_comp = np.empty(len(mesh.vertices), dtype=np.int64)
    for i, comp in enumerate(comps):
        vert_comp[np.fromiter(comp, dtype=np.int64)] = i
    face_comp = vert_comp[mesh.faces[:, 0]]
    comp_areas = np.bincount(face_comp, weights=mesh.area_faces, minlength=len(comps))
    total = comp_areas.sum()
    if total <= 0:
        return 0.0
    return float(100.0 * (1.0 - comp_areas.max() / total))


def main() -> None:
    rows = []
    skipped = []
    for job_dir in sorted(JOBS_DIR.iterdir()):
        if not job_dir.is_dir():
            continue
        for gen_key, filename in GENERATOR_FILES.items():
            mesh_path = job_dir / filename
            if not mesh_path.exists():
                continue
            try:
                mesh = trimesh.load(mesh_path, force="mesh")
                if mesh.vertices.shape[0] == 0 or mesh.faces.shape[0] == 0:
                    raise ValueError("empty mesh")
                # Position-weld UV-seam-split vertices before measuring
                # anything topological (src/refinement/repair.py does the
                # same at every real ingestion point; see Ch.6, "Mesh
                # Ingestion and the Vertex-Welding Requirement" -- without
                # this, exported polygon-soup meshes report thousands of
                # fake components on textured output).
                mesh.merge_vertices(merge_tex=True, merge_norm=True)
                topo = compute_topology(mesh)
                watertight = bool(mesh.is_watertight)
                fmass = floater_mass_pct(mesh)
            except Exception as exc:  # noqa: BLE001
                skipped.append((str(mesh_path.relative_to(_ROOT)), str(exc)))
                continue
            rows.append({
                "job": job_dir.name,
                "generator": gen_key,
                "components": topo["components"],
                "genus": topo["genus"],
                "watertight": int(watertight),
                "floater_mass_pct": fmass,
            })

    if not rows:
        raise SystemExit(f"No generated meshes found under {JOBS_DIR}")

    csv_path = OUT_DIR / "generator_survey.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["job", "generator", "components", "genus",
                                           "watertight", "floater_mass_pct"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path.relative_to(_ROOT)}  ({len(rows)} meshes, {len(skipped)} skipped)")
    if skipped:
        print("skipped (failed to load or empty):")
        for p, e in skipped:
            print(f"  {p}: {e}")

    lines = [
        "=" * 68,
        "  CROSS-GENERATOR DEFECT SURVEY",
        "=" * 68,
        f"  {len(rows)} raw generator outputs already on disk, {len(skipped)} skipped.",
        "",
        f"  {'Generator':<20}{'N':>4}{'comp mean/med':>16}"
        f"{'|genus| mean/med/max':>24}{'watertight':>13}{'|genus|>2':>12}"
        f"{'floater%':>11}",
        "  " + "-" * 98,
    ]
    summary = {}
    for gen_key in GENERATOR_FILES:
        grp = [r for r in rows if r["generator"] == gen_key]
        n = len(grp)
        if n == 0:
            continue
        comps = np.array([r["components"] for r in grp])
        genus_abs = np.abs(np.array([r["genus"] for r in grp]))
        watertight = np.array([r["watertight"] for r in grp])
        fmass = np.array([r["floater_mass_pct"] for r in grp])
        rec = {
            "n": n,
            "comp_mean": float(comps.mean()), "comp_median": float(np.median(comps)),
            "genus_mean": float(genus_abs.mean()), "genus_median": float(np.median(genus_abs)),
            "genus_max": float(genus_abs.max()),
            "watertight_pct": float(100.0 * watertight.mean()),
            "genus_gt2_pct": float(100.0 * (genus_abs > 2).mean()),
            "floater_mean": float(fmass.mean()),
        }
        summary[gen_key] = rec
        lines.append(
            f"  {GENERATOR_LABELS[gen_key]:<20}{n:>4}"
            f"{rec['comp_mean']:>8.2f}/{rec['comp_median']:<7.1f}"
            f"{rec['genus_mean']:>8.2f}/{rec['genus_median']:.1f}/{rec['genus_max']:<6.0f}"
            f"{rec['watertight_pct']:>12.0f}%{rec['genus_gt2_pct']:>11.0f}%"
            f"{rec['floater_mean']:>10.1f}%"
        )
    summary_path = OUT_DIR / "generator_survey_summary.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {summary_path.relative_to(_ROOT)}")
    print()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
