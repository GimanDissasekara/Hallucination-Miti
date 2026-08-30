"""Thesis figures from the GT-recovery benchmark CSV.

Two figures:
  gt_recovery_metrics.png   grouped bars: CD, HD95, angular error, |genus|
                            across corrupted / surface / voxel (means over N)
  gt_recovery_watertight.png  watertight recovery rate per stage
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGES = ["corrupted", "repair_surface", "repair_voxel"]
STAGE_LABELS = ["Corrupted", "Repair (surface)", "Repair (voxel)"]
COLORS = ["#C44E52", "#DD8452", "#55A868"]   # red = damaged, green = our method


def load(csv_path: Path):
    rows = list(csv.DictReader(csv_path.open()))
    by_stage = {s: [r for r in rows if r["stage"] == s] for s in STAGES}
    return by_stage


def _mean(rows, key, absolute=False):
    vals = np.array([float(r[key]) for r in rows])
    if absolute:
        vals = np.abs(vals)
    return float(np.mean(vals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="docs/reports/eval/gt_recovery.csv")
    ap.add_argument("--out-dir", default="docs/reports/eval")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_stage = load(csv_path)
    n = len(by_stage[STAGES[0]])

    # ── Figure 1: error metrics (each normalised to the corrupted baseline so
    #    four different-scaled metrics fit one axis; lower = better) ──────────
    metrics = [("cd", "Chamfer", False), ("hd95", "HD95", False),
               ("angular_mean_deg", "Angular err", False), ("genus", "|genus|", True)]
    corrupted_ref = {k: _mean(by_stage["corrupted"], k, a) for k, _, a in metrics}

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(metrics))
    w = 0.26
    for i, stage in enumerate(STAGES):
        heights = []
        for k, _, a in metrics:
            ref = corrupted_ref[k] or 1.0
            heights.append(_mean(by_stage[stage], k, a) / ref)
        ax.bar(x + (i - 1) * w, heights, w, label=STAGE_LABELS[i], color=COLORS[i])
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics])
    ax.set_ylabel("Error relative to corrupted (lower = better)")
    ax.set_title(f"Ground-truth recovery under controlled corruption (N={n})")
    ax.axhline(1.0, color="gray", ls="--", lw=0.8)
    ax.legend()
    fig.tight_layout()
    f1 = out_dir / "gt_recovery_metrics.png"
    fig.savefig(f1, dpi=150)
    print(f"  wrote {f1}")

    # ── Figure 2: watertight recovery rate ─────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 4.5))
    rates = [100.0 * np.mean([int(r["watertight"]) for r in by_stage[s]]) for s in STAGES]
    ax.bar(STAGE_LABELS, rates, color=COLORS)
    ax.set_ylabel("Watertight meshes (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Watertight recovery (N={n})")
    for i, v in enumerate(rates):
        ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontweight="bold")
    fig.tight_layout()
    f2 = out_dir / "gt_recovery_watertight.png"
    fig.savefig(f2, dpi=150)
    print(f"  wrote {f2}")


if __name__ == "__main__":
    main()
