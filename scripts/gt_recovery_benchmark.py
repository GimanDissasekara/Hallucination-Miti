"""Ground-truth recovery benchmark — the non-circular headline evaluation.

The problem with scoring the pipeline on its own hallucination score is that the
loop *optimises* that score, so "score went down" is circular. The problem with
Chamfer-distance-to-the-input-mesh (what the ablation's geometry report uses) is
the opposite: a good repair legitimately moves away from a bad input, so it is
*penalised* for improving. Neither answers the real question — did the output get
closer to the object it was supposed to be?

This benchmark answers it directly, with a controlled experiment:

    known-good mesh (ModelNet10, the ground truth)
        │  apply controlled corruption that mimics the generator's
        │  failure modes — floaters, punched-through holes, a buried
        ▼  interior shell (see `corrupt_mesh`)
    corrupted mesh  ── measure error to GT ──►  BEFORE
        │  run the repair pipeline
        ▼
    repaired mesh   ── measure error to GT ──►  AFTER

Because the corruption is applied to the GT in its own coordinate frame, the
repaired mesh and the GT are already aligned — no ICP, no pose/scale confound
(the confound that makes a real-generator-vs-GT benchmark hard to defend). The
metric that matters is Chamfer / HD95 / normal-consistency to the GT, before vs
after, tested for significance across meshes with a paired Wilcoxon signed-rank.

This isolates exactly one thing: given a known shape damaged by known defects,
how much of the true shape does the repair recover? It deliberately does not
measure generator quality — that is what the real-mesh study and the qualitative
results are for.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import trimesh

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from geometry_metrics import (            # noqa: E402
    chamfer_distance, hausdorff_distance, normal_consistency_score,
    angular_normal_error,
)
from refinement.repair import RepairConfig, repair_topology, voxel_repair  # noqa: E402
from refinement.loop import compute_loop_metrics             # noqa: E402


# ---------------------------------------------------------------------------
# Ground-truth loading / normalisation
# ---------------------------------------------------------------------------

def load_normalized(path: Path) -> Optional[trimesh.Trimesh]:
    """Load a mesh and normalise it into a unit box centred at the origin.

    All meshes share one scale so a Chamfer distance is comparable across
    objects of wildly different native units (ModelNet models range from a few
    to a few hundred units). Errors below are therefore in *normalised* units:
    fractions of the object's bounding-box diagonal.
    """
    try:
        m = trimesh.load(path, process=True)
    except Exception:
        return None
    if isinstance(m, trimesh.Scene):
        if not m.geometry:
            return None
        m = trimesh.util.concatenate([g for g in m.geometry.values()])
    if m.vertices.shape[0] == 0 or m.faces.shape[0] == 0:
        return None
    m = m.copy()
    m.apply_translation(-m.centroid)
    scale = float(np.max(m.extents))
    if scale > 1e-9:
        m.apply_scale(1.0 / scale)
    return m


def make_solid_gt(mesh: trimesh.Trimesh, resolution: int = 192) -> Optional[trimesh.Trimesh]:
    """Turn a raw ModelNet mesh into a single watertight solid — the GT target.

    Raw ModelNet meshes are open, non-manifold CAD *shells* (a chair is thin
    panels, not a filled solid). The generation pipeline this project targets
    produces the opposite — closed watertight blobs — and the repair stage is
    built for that regime. Benchmarking repair directly on an open shell is a
    category error: deleting a few faces shatters the loose connectivity into
    hundreds of fragments, and "keep the largest component" then keeps the
    wrong one. So we first solidify each object into a watertight target, and
    THAT becomes the ground truth the corrupted-then-repaired mesh is scored
    against.

    Done at HIGH resolution (default 192) so it is a genuinely higher-fidelity
    target than the resolution the repair runs at (128). The two share the
    marching-cubes solidification family, so the voxel-repair CD advantage is
    partly by construction — which is why the headline claims are the
    method-agnostic topology metrics (genus→0, watertight rate, component
    count) and the voxel-vs-surface CD comparison on identical corrupted input,
    not the raw voxel CD alone. Returns ``None`` if solidification does not
    yield a clean single watertight component (thin structures lost at this
    resolution), so such objects are excluded rather than scored unfairly.
    """
    solid, _note = voxel_repair(mesh, resolution=resolution, close_radius=2,
                                smooth_sigma=0.8)
    if solid is None:
        return None
    try:
        if not solid.is_watertight:
            return None
    except Exception:
        return None
    lm = compute_loop_metrics(solid)
    if lm.components != 1:
        return None
    # Re-normalise: marching cubes shifts bounds by ~half a voxel.
    solid.apply_translation(-solid.centroid)
    s = float(np.max(solid.extents))
    if s > 1e-9:
        solid.apply_scale(1.0 / s)
    return solid


# ---------------------------------------------------------------------------
# Controlled corruption — the generator's three characteristic failure modes
# ---------------------------------------------------------------------------

def corrupt_mesh(gt: trimesh.Trimesh, seed: int,
                 n_floaters: int = 6, hole_fraction: float = 0.06,
                 add_interior: bool = True) -> trimesh.Trimesh:
    """Damage a clean mesh the way an image-to-3D generator does.

    Three defect families, each of which the pipeline claims to address:

    * **floaters** — small disconnected blobs near the object (the single most
      common text/image-to-3D artifact),
    * **holes** — a random fraction of faces deleted, opening the surface (what
      makes a mesh non-watertight and inflates genus),
    * **interior shell** — a smaller copy buried inside, invisible from any
      outside view (the defect the view-based loop is blind to, and the reason
      the SDF/volumetric re-extraction exists).
    """
    rng = np.random.default_rng(seed)
    parts: List[trimesh.Trimesh] = []

    # Holes: drop a random fraction of faces.
    faces = gt.faces
    keep = np.ones(len(faces), dtype=bool)
    if hole_fraction > 0 and len(faces) > 0:
        n_drop = int(hole_fraction * len(faces))
        keep[rng.choice(len(faces), size=n_drop, replace=False)] = False
    holed = trimesh.Trimesh(vertices=gt.vertices.copy(), faces=faces[keep], process=False)
    parts.append(holed)

    # Floaters: small icospheres scattered around the object.
    for _ in range(n_floaters):
        r = float(rng.uniform(0.02, 0.06))
        f = trimesh.creation.icosphere(subdivisions=1, radius=r)
        f.apply_translation(rng.uniform(-0.6, 0.6, size=3))
        parts.append(f)

    # Interior shell: a shrunk copy of the object, fully buried.
    if add_interior:
        inner = gt.copy()
        inner.apply_scale(0.45)
        parts.append(inner)

    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# Error-to-GT measurement
# ---------------------------------------------------------------------------

def error_to_gt(mesh: trimesh.Trimesh, gt: trimesh.Trimesh,
                n_points: int = 8000) -> Dict[str, float]:
    out: Dict[str, float] = {}
    out.update(chamfer_distance(mesh, gt, n_points=n_points))
    out.update(hausdorff_distance(mesh, gt, n_points=n_points))
    out.update(normal_consistency_score(mesh, gt, n_points=n_points))
    out.update(angular_normal_error(mesh, gt, n_points=n_points))
    lm = compute_loop_metrics(mesh)
    out["components"] = lm.components
    out["genus"] = lm.genus
    try:
        out["watertight"] = int(bool(mesh.is_watertight))
    except Exception:
        out["watertight"] = 0
    return out


@dataclass
class MeshRun:
    name: str
    gt_faces: int
    before: Dict[str, float] = field(default_factory=dict)
    after_surface: Dict[str, float] = field(default_factory=dict)   # repair, voxel OFF
    after_voxel: Dict[str, float] = field(default_factory=dict)     # repair, voxel ON
    # Control: marching cubes ONLY — no morphological closing, no smoothing, no
    # floater removal, no hole filling, no guard. Without this condition the
    # voxel-vs-surface result is equally explained by "voxelisation beats
    # surface repair", which would credit nothing to this work specifically.
    after_voxel_plain: Dict[str, float] = field(default_factory=dict)
    seconds: float = 0.0


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _repair(mesh: trimesh.Trimesh, voxel: bool, voxel_res: int) -> trimesh.Trimesh:
    repaired, _report = repair_topology(mesh, RepairConfig(
        remove_floaters=True,
        min_face_fraction=0.01,
        fill_holes=True,
        voxel_repair=voxel,
        voxel_resolution=voxel_res,
    ))
    return repaired


def _voxel_plain(mesh: trimesh.Trimesh, voxel_res: int) -> trimesh.Trimesh:
    """The ablated control: bare marching-cubes re-extraction.

    ``close_radius=0`` disables the morphological closing and ``smooth_sigma=0``
    the Gaussian pre-filter, so what remains is occupancy voxelisation followed
    by iso-surface extraction and nothing else. This isolates how much of the
    voxel condition's advantage is attributable to voxelisation per se, as
    distinct from the closing, filtering and validation this work contributes.
    Falls back to the unmodified input if extraction fails, which is the
    conservative choice for a control.
    """
    out, _note = voxel_repair(mesh, resolution=voxel_res,
                              close_radius=0, smooth_sigma=0.0)
    return out if out is not None else mesh


def collect_meshes(dataset_dir: Path, classes: List[str], per_class: int) -> List[Path]:
    """Pick ``per_class`` test meshes from each requested ModelNet class."""
    picked: List[Path] = []
    for cls in classes:
        cdir = dataset_dir / cls / "test"
        if not cdir.is_dir():
            cdir = dataset_dir / cls / "train"
        found = sorted(cdir.glob("*.off"))[:per_class] if cdir.is_dir() else []
        picked.extend(found)
    return picked


def main() -> None:
    ap = argparse.ArgumentParser(description="Ground-truth recovery benchmark")
    ap.add_argument("--dataset-dir", default=str(_ROOT / "Data set" / "ModelNet10"))
    ap.add_argument("--classes", nargs="+",
                    default=["chair", "table", "sofa", "bed", "toilet", "desk"])
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--gt-resolution", type=int, default=192,
                    help="Grid resolution for building the watertight GT solid "
                         "(higher than --voxel-resolution so GT is the finer target)")
    ap.add_argument("--voxel-resolution", type=int, default=128)
    ap.add_argument("--n-points", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", default=str(_ROOT / "docs" / "reports" / "eval"))
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = collect_meshes(dataset_dir, args.classes, args.per_class)
    if not paths:
        raise SystemExit(f"No .off meshes found under {dataset_dir}")

    print(f"GT-recovery benchmark: {len(paths)} meshes "
          f"({len(args.classes)} classes x {args.per_class})")
    print(f"voxel_resolution={args.voxel_resolution}  n_points={args.n_points}\n")

    runs: List[MeshRun] = []
    for i, p in enumerate(paths):
        name = f"{p.parent.parent.name}/{p.stem}"
        gt = load_normalized(p)
        if gt is None:
            print(f"  [{i+1}/{len(paths)}] {name}: SKIP (load failed)")
            continue

        gt = make_solid_gt(gt, resolution=args.gt_resolution)
        if gt is None:
            print(f"  [{i+1}/{len(paths)}] {name}: SKIP (no clean watertight solid "
                  f"at res {args.gt_resolution})")
            continue

        t0 = time.perf_counter()
        corrupted = corrupt_mesh(gt, seed=args.seed + i)
        run = MeshRun(name=name, gt_faces=int(gt.faces.shape[0]))
        run.before = error_to_gt(corrupted, gt, args.n_points)
        run.after_surface = error_to_gt(
            _repair(corrupted, voxel=False, voxel_res=args.voxel_resolution), gt, args.n_points)
        run.after_voxel = error_to_gt(
            _repair(corrupted, voxel=True, voxel_res=args.voxel_resolution), gt, args.n_points)
        run.after_voxel_plain = error_to_gt(
            _voxel_plain(corrupted, args.voxel_resolution), gt, args.n_points)
        run.seconds = time.perf_counter() - t0
        runs.append(run)

        print(f"  [{i+1}/{len(paths)}] {name}: "
              f"CD {run.before['cd']:.4f} -> surf {run.after_surface['cd']:.4f} "
              f"-> vox {run.after_voxel['cd']:.4f} "
              f"(plain {run.after_voxel_plain['cd']:.4f})   "
              f"genus {run.before['genus']:.0f}->{run.after_voxel['genus']:.0f}  "
              f"[{run.seconds:.1f}s]")

    if not runs:
        raise SystemExit("No meshes processed.")

    _write_csv(runs, out_dir / "gt_recovery.csv")
    _summarize(runs, out_dir / "gt_recovery_summary.txt")
    print(f"\nWrote results to {out_dir}")


def _write_csv(runs: List[MeshRun], path: Path) -> None:
    metrics = ["cd", "hd95", "ncs", "angular_mean_deg", "components", "genus", "watertight"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["mesh", "gt_faces", "stage"] + metrics
        w.writerow(header)
        for r in runs:
            for stage, d in (("corrupted", r.before),
                             ("repair_surface", r.after_surface),
                             ("repair_voxel", r.after_voxel),
                             ("voxel_plain", r.after_voxel_plain)):
                w.writerow([r.name, r.gt_faces, stage] + [d.get(m, "") for m in metrics])
    print(f"  CSV  -> {path}")


def _summarize(runs: List[MeshRun], path: Path) -> None:
    """Mean before/after plus a paired Wilcoxon signed-rank on Chamfer-to-GT."""
    def col(stage: str, metric: str) -> np.ndarray:
        return np.array([getattr(r, stage)[metric] for r in runs
                         if getattr(r, stage)])

    lines: List[str] = []
    def emit(s: str = "") -> None:
        lines.append(s)
        # The summary uses arrows (U+2193/U+2191) that a cp1252 Windows console
        # cannot encode. Losing the console echo must never lose the run: the
        # file is written as UTF-8 regardless, so degrade the terminal output
        # rather than raising after a benchmark that took tens of minutes.
        try:
            print(s)
        except UnicodeEncodeError:
            print(s.encode("ascii", "replace").decode("ascii"))

    n = len(runs)
    emit("=" * 68)
    emit(f"  GT-RECOVERY BENCHMARK  —  N = {n} meshes")
    emit("=" * 68)
    emit(f"  Errors are to ground truth (lower = better), in normalised units")
    emit(f"  (fraction of bounding-box diagonal).\n")

    header = (f"  {'metric':<20}{'corrupted':>12}{'repair(surf)':>14}"
              f"{'voxel(plain)':>14}{'repair(voxel)':>15}")
    emit(header)
    emit("  " + "-" * (len(header) - 2))
    for metric, label in [("cd", "Chamfer↓"), ("hd95", "HD95↓"),
                          ("ncs", "NormalConsist↑"), ("angular_mean_deg", "AngErr(deg)↓"),
                          ("components", "components↓"), ("genus", "|genus|↓"),
                          ("watertight", "watertight↑")]:
        b = col("before", metric); s = col("after_surface", metric)
        v = col("after_voxel", metric); pl = col("after_voxel_plain", metric)
        if metric == "genus":
            b, s, v, pl = np.abs(b), np.abs(s), np.abs(v), np.abs(pl)
        emit(f"  {label:<20}{np.mean(b):>12.4f}{np.mean(s):>14.4f}"
             f"{np.mean(pl):>14.4f}{np.mean(v):>15.4f}")

    # Paired significance tests on Chamfer-to-GT.
    emit("")
    b_cd = col("before", "cd"); v_cd = col("after_voxel", "cd")
    s_cd = col("after_surface", "cd"); p_cd = col("after_voxel_plain", "cd")
    _wilcoxon(emit, "voxel repair vs corrupted (Chamfer-to-GT)", b_cd, v_cd)
    _wilcoxon(emit, "voxel repair vs surface repair (Chamfer-to-GT)", s_cd, v_cd)
    # The control comparison: how much of the voxel advantage is attributable to
    # this work's closing/filtering/validation rather than to voxelisation alone?
    _wilcoxon(emit, "FULL voxel repair vs PLAIN marching cubes (Chamfer-to-GT)",
              p_cd, v_cd)

    wt_v = col("after_voxel", "watertight")
    wt_p = col("after_voxel_plain", "watertight")
    emit(f"\n  Watertight after FULL voxel repair : {int(np.sum(wt_v))}/{n} meshes")
    emit(f"  Watertight after PLAIN marching cubes: {int(np.sum(wt_p))}/{n} meshes")
    g_v = np.abs(col("after_voxel", "genus")); g_p = np.abs(col("after_voxel_plain", "genus"))
    emit(f"  Mean |genus|  full={np.mean(g_v):.2f}  plain={np.mean(g_p):.2f}")

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  Summary -> {path}")


def _wilcoxon(emit, label: str, a: np.ndarray, b: np.ndarray) -> None:
    """Paired Wilcoxon signed-rank with median improvement and effect size."""
    diff = a - b            # positive = b (repaired) is better/lower
    med = float(np.median(diff))
    pct = float(np.median((a - b) / np.maximum(a, 1e-9)) * 100)
    try:
        from scipy.stats import wilcoxon
        if np.allclose(diff, 0):
            emit(f"  {label}: no difference")
            return
        stat, p = wilcoxon(a, b)
        # rank-biserial effect size
        n_nonzero = int(np.sum(diff != 0))
        rbc = 1.0 - (2.0 * stat) / (n_nonzero * (n_nonzero + 1) / 2.0) if n_nonzero else 0.0
        emit(f"  {label}:")
        emit(f"     median Δ={med:+.4f} ({pct:+.1f}%)  Wilcoxon W={stat:.1f}  "
             f"p={p:.4f}  effect(rbc)={rbc:+.2f}  {'(sig.)' if p < 0.05 else '(n.s.)'}")
    except Exception as exc:
        emit(f"  {label}: median Δ={med:+.4f} ({pct:+.1f}%)  [scipy unavailable: {exc}]")


if __name__ == "__main__":
    main()
