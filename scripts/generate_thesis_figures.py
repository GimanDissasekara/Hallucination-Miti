"""Generate the diagram and chart figures for the thesis (thesis/latex/figures/).

This script covers the figures that are pure diagrams or pure data charts —
no 3D mesh rendering involved:

    fig_2_1_evolution_timeline   fig_5_1_architecture   fig_6_2_workflow
    fig_4_1_pipeline             fig_5_2_dataflow
    fig_7_3_generator_survey     fig_5_3_process

The mesh-based figures (fig_1_1, fig_3_1, fig_4_2) use the project's own
rendering/critic/grounding code and are built separately by
generate_thesis_mesh_figures.py.

Run from the repo root:  .venv\\Scripts\\python.exe scripts\\generate_thesis_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
OUT = _ROOT / "thesis" / "latex" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Shared palette (muted, print-friendly — matches the rest of the thesis)
# ---------------------------------------------------------------------------
C_BLUE = "#3b6ea5"
C_BLUE_LT = "#dbe7f3"
C_GREEN = "#5a9367"
C_GREEN_LT = "#dfeee2"
C_ORANGE = "#c98a3b"
C_ORANGE_LT = "#f5e6d0"
C_RED = "#b6483f"
C_RED_LT = "#f6dedb"
C_GREY = "#6b7280"
C_GREY_LT = "#e9ebee"
C_YELLOW_LT = "#f7edcf"
C_TEXT = "#1f2937"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "text.color": C_TEXT,
    "axes.edgecolor": C_TEXT,
})


# ---------------------------------------------------------------------------
# Small diagram toolkit
# ---------------------------------------------------------------------------
def box(ax, cx, cy, w, h, title, subtitle=None, fc=C_BLUE_LT, ec=C_BLUE,
        fontsize=10.5, title_weight="bold", rounding=0.06, lw=1.4, zorder=3):
    p = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad=0,rounding_size={rounding}",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=zorder,
    )
    ax.add_patch(p)
    if subtitle:
        ax.text(cx, cy + h * 0.16, title, ha="center", va="center",
                 fontsize=fontsize, fontweight=title_weight, color=C_TEXT, zorder=zorder + 1)
        ax.text(cx, cy - h * 0.26, subtitle, ha="center", va="center",
                 fontsize=fontsize - 2.0, color=C_TEXT, zorder=zorder + 1)
    else:
        ax.text(cx, cy, title, ha="center", va="center",
                 fontsize=fontsize, fontweight=title_weight, color=C_TEXT, zorder=zorder + 1)
    return (cx, cy, w, h)


def diamond(ax, cx, cy, w, h, text, fc=C_YELLOW_LT, ec=C_ORANGE, fontsize=9.5, zorder=3):
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    p = mpatches.Polygon(pts, closed=True, linewidth=1.4, edgecolor=ec, facecolor=fc, zorder=zorder)
    ax.add_patch(p)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, color=C_TEXT, zorder=zorder + 1)


def arrow(ax, p1, p2, text=None, color=C_TEXT, ls="-", rad=0.0, lw=1.3,
          fontsize=9, text_dxy=(0, 0.10), zorder=2, style="-|>"):
    a = FancyArrowPatch(
        p1, p2, arrowstyle=style, mutation_scale=13,
        connectionstyle=f"arc3,rad={rad}", linewidth=lw, linestyle=ls,
        color=color, zorder=zorder, shrinkA=2, shrinkB=2,
    )
    ax.add_patch(a)
    if text:
        mx = (p1[0] + p2[0]) / 2 + text_dxy[0]
        my = (p1[1] + p2[1]) / 2 + text_dxy[1]
        ax.text(mx, my, text, ha="center", va="center", fontsize=fontsize,
                 color=color, zorder=zorder + 1,
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def new_ax(figsize, xlim, ylim):
    fig, ax = plt.subplots(figsize=figsize, dpi=220)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    return fig, ax


def save(fig, name):
    path = OUT / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)
    print(f"  wrote {path.relative_to(_ROOT)}  ({path.stat().st_size/1024:.1f} KB)")


# ---------------------------------------------------------------------------
# fig_2_1_evolution_timeline
# ---------------------------------------------------------------------------
def fig_evolution_timeline():
    fig, ax = new_ax((13.0, 5.0), (-0.5, 13.0), (-2.6, 3.2))

    milestones = [
        (0.0, "2017", "Point Set\nGeneration", 1.45, C_GREY_LT, C_GREY),
        (1.75, "2020", "NeRF", 1.3, C_GREY_LT, C_GREY),
        (3.55, "2022", "Dream Fields,\nPoint-E, VoxGRAF", 1.65, C_BLUE_LT, C_BLUE),
        (5.35, "2022", "DreamFusion\n(SDS)", 1.5, C_BLUE_LT, C_BLUE),
        (7.55, "2023", "Magic3D, Fantasia3D,\nProlificDreamer,\nShap-E, Zero-1-to-3,\n3DGS", 2.15, C_BLUE_LT, C_BLUE),
        (10.05, "2024", "MeshGPT,\nHallo3D", 1.45, C_ORANGE_LT, C_ORANGE),
        (12.1, "2026", "This work\n(AGD)", 1.55, C_GREEN_LT, C_GREEN),
    ]

    ax.axhline(0, color=C_TEXT, lw=1.4, zorder=1)
    for x, year, label, bw, fc, ec in milestones:
        ax.plot([x, x], [-0.08, 0.08], color=C_TEXT, lw=1.4, zorder=2)
        ax.text(x, 0.34, year, ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        box(ax, x, 1.05, bw, 1.05, label, fc=fc, ec=ec, fontsize=8.1, title_weight="normal")

    # Swim lanes
    x_end = 12.1
    lane_y_top, lane_y_bot = -1.05, -2.05
    ax.add_patch(mpatches.FancyBboxPatch((-0.4, lane_y_top - 0.35), x_end + 0.9, 0.7,
                 boxstyle="round,pad=0", fc=C_GREEN_LT, ec="none", zorder=0, alpha=0.6))
    ax.add_patch(mpatches.FancyBboxPatch((-0.4, lane_y_bot - 0.35), x_end + 0.9, 0.7,
                 boxstyle="round,pad=0", fc=C_RED_LT, ec="none", zorder=0, alpha=0.6))

    xs = np.linspace(0, x_end, 100)
    ax.plot(xs, lane_y_top + 0.32 * (xs / x_end) ** 0.7, color=C_GREEN, lw=2.4, zorder=2)
    ax.annotate("", xy=(x_end + 0.15, lane_y_top + 0.335), xytext=(x_end - 0.4, lane_y_top + 0.30),
                arrowprops=dict(arrowstyle="-|>", color=C_GREEN, lw=2.4))
    ax.text(-0.35, lane_y_top, "Visual\nquality", ha="right", va="center", fontsize=9.5,
             fontweight="bold", color=C_GREEN)

    ax.plot(xs, np.full_like(xs, lane_y_bot), color=C_RED, lw=2.4, zorder=2)
    ax.annotate("", xy=(x_end + 0.15, lane_y_bot), xytext=(x_end - 0.4, lane_y_bot),
                arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=2.4))
    ax.text(-0.35, lane_y_bot, "Geometric /\ntopological\ncorrectness", ha="right", va="center",
             fontsize=9.5, fontweight="bold", color=C_RED)

    ax.annotate("", xy=(x_end - 0.65, lane_y_top + 0.29), xytext=(x_end - 0.65, lane_y_bot),
                arrowprops=dict(arrowstyle="<->", color=C_TEXT, lw=1.2, ls="dashed"))
    ax.text(x_end - 0.4, (lane_y_top + lane_y_bot) / 2, "widening\ngap", ha="left", va="center",
             fontsize=8.8, style="italic", color=C_TEXT)

    save(fig, "fig_2_1_evolution_timeline")


# ---------------------------------------------------------------------------
# fig_4_1_pipeline
# ---------------------------------------------------------------------------
def fig_pipeline():
    fig, ax = new_ax((12.5, 4.4), (-0.6, 13.6), (-2.1, 2.5))

    stages = [
        ("1 · Topology\nRepair", "volumetric re-extraction,\nfloater removal,\nhole filling", C_BLUE_LT, C_BLUE),
        ("2 · Multi-View\nRender", "RGB / depth / silhouette /\nnormal / edge", C_BLUE_LT, C_BLUE),
        ("3 · Detect", "consistency, Janus,\ndepth anomaly,\nimage reference", C_BLUE_LT, C_BLUE),
        ("4 · Ground", "critic scores + projected\nview severities to\nper-vertex weights", C_BLUE_LT, C_BLUE),
        ("5 · Refine", "anchored Laplacian,\nCLIP + silhouette,\nSDS", C_BLUE_LT, C_BLUE),
        ("6 · Score\n& Guard", "accept / reject", C_ORANGE_LT, C_ORANGE),
    ]
    n = len(stages)
    xs = np.linspace(0.9, 12.1, n)
    w, h = 1.85, 1.55
    for x, (title, sub, fc, ec) in zip(xs, stages):
        box(ax, x, 0.35, w, h, title, sub, fc=fc, ec=ec, fontsize=10, rounding=0.10)
    for i in range(n - 1):
        arrow(ax, (xs[i] + w / 2, 0.35), (xs[i + 1] - w / 2, 0.35), lw=1.6)

    ax.text(xs[0], 0.35 - h / 2 - 0.35, "runs once at\niteration 0", ha="center", va="top",
             fontsize=8.3, style="italic", color=C_GREY)

    arrow(ax, (xs[-1], 0.35 + h / 2), (xs[1], 1.85), rad=-0.28, color=C_GREEN, lw=1.7,
          text="accepted → next iteration", text_dxy=(0, 0.10), fontsize=9)

    arrow(ax, (xs[-1] - 0.3, 0.35 - h / 2), (xs[4], -1.7), rad=0.25, color=C_RED, lw=1.7, ls="dashed",
          text="rejected → rollback +\nhalve step size", text_dxy=(0, -0.05), fontsize=8.6)

    save(fig, "fig_4_1_pipeline")


# ---------------------------------------------------------------------------
# fig_5_1_architecture
# ---------------------------------------------------------------------------
def fig_architecture():
    fig, ax = new_ax((11.5, 8.6), (-0.3, 11.3), (-0.3, 12.6))

    bands = [
        (11.4, "Presentation Layer", C_BLUE_LT, C_BLUE,
         ["Upload Panel", "Mesh Viewer", "Live Progress", "Metrics Panel", "Topology Chart"]),
        (9.1, "Orchestration Layer", C_GREEN_LT, C_GREEN,
         ["Job Manager", "Event Stream (SSE)", "Accelerator Lock", "Quality Gate"]),
        (6.8, "Generation Layer", C_YELLOW_LT, "#b5952e",
         ["Local Generator (Shap-E)", "Online Generator (commercial API)"]),
        (4.5, "Correction Layer — the research contribution", C_ORANGE_LT, C_ORANGE,
         ["Repair", "Render", "Detect", "Ground", "Refine", "Guard"]),
        (2.0, "Analysis Layer", C_GREY_LT, C_GREY,
         ["Discriminator", "Geometry Metrics", "Ablation Harness", "Ground-Truth Benchmark"]),
    ]

    band_h = 1.9
    for cy, title, fc, ec, items in bands:
        lw = 2.4 if "contribution" in title else 1.4
        band = FancyBboxPatch((0.3, cy - band_h / 2), 10.7, band_h,
                               boxstyle="round,pad=0,rounding_size=0.08",
                               linewidth=lw, edgecolor=ec, facecolor=fc, zorder=1)
        ax.add_patch(band)
        ax.text(0.55, cy + band_h / 2 - 0.32, title, ha="left", va="center",
                 fontsize=10.5, fontweight="bold", color=C_TEXT, zorder=2)

        m = len(items)
        item_w = 10.0 / m - 0.18
        xs = np.linspace(0.3 + 0.55 + item_w / 2, 10.7 - 0.15 - item_w / 2, m)
        for x, label in zip(xs, items):
            box(ax, x, cy - 0.42, item_w, 0.72, label, fc="white", ec=ec,
                fontsize=8.6, title_weight="normal", rounding=0.12, lw=1.1, zorder=3)

    for cy1, cy2 in [(11.4, 9.1), (9.1, 6.8), (6.8, 4.5), (4.5, 2.0)]:
        arrow(ax, (5.65, cy1 - band_h / 2), (5.65, cy2 + band_h / 2), lw=1.6)

    arrow(ax, (10.5, 4.5 + band_h / 2 - 0.15), (10.5, 9.1 - band_h / 2 + 0.15),
          rad=0.35, color=C_GREY, ls="dashed", lw=1.3,
          text="progress events", text_dxy=(0.55, 0), fontsize=8.6)

    save(fig, "fig_5_1_architecture")


# ---------------------------------------------------------------------------
# fig_5_2_dataflow  (UML-style sequence diagram)
# ---------------------------------------------------------------------------
def fig_dataflow():
    fig, ax = new_ax((11.5, 9.2), (-0.3, 11.3), (-0.6, 13.4))

    lanes = ["Browser", "Orchestrator", "Generator", "Correction Loop", "Analysis"]
    xs = np.linspace(1.0, 10.3, len(lanes))
    top = 12.8
    bottom = 0.1
    for x, name in zip(xs, lanes):
        box(ax, x, top, 1.9, 0.6, name, fc=C_BLUE_LT, ec=C_BLUE, fontsize=9.5, rounding=0.12)
        ax.plot([x, x], [top - 0.3, bottom], color=C_GREY, lw=1.1, ls=(0, (4, 3)), zorder=1)

    B, O, G, L, A = xs
    y = top - 0.75
    step = 0.72

    def msg(x1, x2, label, dy=step, color=C_TEXT, fontsize=8.2):
        nonlocal y
        arrow(ax, (x1, y), (x2, y), text=label, color=color, fontsize=fontsize,
              text_dxy=(0, 0.16), lw=1.2)
        y -= dy

    msg(B, O, "submit photograph + parameters")
    msg(O, B, "job identifier")
    msg(B, O, "open event stream (held open)")
    msg(O, G, "generate (under accelerator lock)")
    msg(G, O, "mesh")

    ax.add_patch(mpatches.Rectangle((O - 0.55, y - 0.05), 1.1, 0.42, fc=C_YELLOW_LT, ec=C_ORANGE, lw=1.0, zorder=2))
    ax.text(O, y + 0.16, "quality gate:\nscore, re-roll if below threshold", ha="center", va="center",
             fontsize=7.4, zorder=3)
    y -= 0.62

    msg(O, B, "generated: vertex and face counts")

    loop_top = y + 0.28
    msg(O, L, "run iteration")
    msg(L, O, "progress event\n(repair/render/detect/ground/refine/guard)", dy=0.85, fontsize=7.6)
    msg(O, B, "stream event")
    loop_bottom = y + 0.18
    ax.add_patch(mpatches.FancyBboxPatch((B - 0.75, loop_bottom), (L - B) + 1.5, loop_top - loop_bottom,
                 boxstyle="round,pad=0", fc="none", ec=C_GREY, lw=1.2, ls="dashed", zorder=1))
    ax.text(B - 0.6, loop_top - 0.14, "loop  for each outer iteration", ha="left", va="top",
             fontsize=8.0, style="italic", color=C_GREY,
             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))

    msg(L, A, "corrected mesh")
    msg(A, O, "metrics before/after")
    msg(O, B, "done: audit + both mesh URLs", dy=0)

    save(fig, "fig_5_2_dataflow")


# ---------------------------------------------------------------------------
# fig_5_3_process  (deployment diagram)
# ---------------------------------------------------------------------------
def cloud(ax, cx, cy, scale=1.0, fc="#eef2f7", ec=C_GREY):
    offsets = [(-0.55, -0.05, 0.55), (0.0, 0.28, 0.68), (0.55, -0.05, 0.55),
               (-0.15, -0.32, 0.55), (0.25, -0.32, 0.5)]
    for dx, dy, r in offsets:
        ax.add_patch(Ellipse((cx + dx * scale, cy + dy * scale), 1.15 * r * scale, 0.85 * r * scale,
                              fc=fc, ec="none", zorder=2))
    outline = mpatches.FancyBboxPatch((cx - 1.05 * scale, cy - 0.42 * scale), 2.1 * scale, 0.95 * scale,
                                       boxstyle="round,pad=0,rounding_size=0.4", fc="none", ec=ec, lw=1.3, zorder=3)
    ax.add_patch(outline)


def fig_process():
    fig, ax = new_ax((11.0, 7.2), (-0.3, 11.3), (-0.3, 9.0))

    ax.add_patch(mpatches.FancyBboxPatch((0.3, 2.6), 10.7, 5.9, boxstyle="round,pad=0,rounding_size=0.12",
                 fc="#f7f8fa", ec=C_TEXT, lw=1.6, zorder=0))
    ax.text(0.65, 8.15, "Host machine — RTX 2050, 4 GB VRAM", ha="left", va="center",
             fontsize=10.5, fontweight="bold")

    # left box
    lx, ly, lw_, lh = 3.05, 5.35, 5.3, 4.9
    ax.add_patch(mpatches.FancyBboxPatch((lx - lw_ / 2, ly - lh / 2), lw_, lh,
                 boxstyle="round,pad=0,rounding_size=0.10", fc=C_BLUE_LT, ec=C_BLUE, lw=1.6, zorder=1))
    ax.text(lx, ly + lh / 2 - 0.35, "Server process — primary environment", ha="center", va="center",
             fontsize=9.6, fontweight="bold")
    sub_items = ["Web API and job orchestration", "Correction loop", "CLIP and diffusion guidance",
                 "Quantised multimodal detector (CPU)", "Evaluation harnesses"]
    sy = ly + lh / 2 - 0.95
    for it in sub_items:
        box(ax, lx, sy, lw_ - 0.7, 0.62, it, fc="white", ec=C_BLUE, fontsize=8.3,
            title_weight="normal", rounding=0.10, lw=1.0, zorder=2)
        sy -= 0.85

    # right box
    rx, ry, rw_, rh = 8.65, 5.35, 3.6, 2.0
    ax.add_patch(mpatches.FancyBboxPatch((rx - rw_ / 2, ry - rh / 2), rw_, rh,
                 boxstyle="round,pad=0,rounding_size=0.10", fc=C_YELLOW_LT, ec="#b5952e", lw=1.6, zorder=1))
    ax.text(rx, ry + rh / 2 - 0.30, "Generation subprocess —\nisolated environment", ha="center", va="center",
             fontsize=9.3, fontweight="bold")
    box(ax, rx, ry - 0.35, rw_ - 0.6, 0.62, "Local feed-forward\ngenerator (accelerator)",
        fc="white", ec="#b5952e", fontsize=8.0, title_weight="normal", rounding=0.10, lw=1.0, zorder=2)

    arrow(ax, (lx + lw_ / 2 + 0.05, ry + 0.6), (rx - rw_ / 2 - 0.05, ry + 0.6),
          text="subprocess invocation,\nserialised by exclusive lock", fontsize=8.0, lw=2.0,
          text_dxy=(0, 0.36))
    # Drawn padlock glyph (avoids relying on emoji-font coverage for PDF/print output).
    lock_x, lock_y = (lx + lw_ / 2 + rx - rw_ / 2) / 2, ry + 0.62
    ax.add_patch(mpatches.FancyBboxPatch((lock_x - 0.09, lock_y - 0.09), 0.18, 0.14,
                 boxstyle="round,pad=0,rounding_size=0.02", fc=C_TEXT, ec="none", zorder=4))
    ax.add_patch(mpatches.Arc((lock_x, lock_y + 0.045), 0.14, 0.14, theta1=0, theta2=180,
                 lw=2.0, color=C_TEXT, zorder=4))

    cloud_x, cloud_y = 10.55, 1.35
    cloud(ax, cloud_x, cloud_y, scale=0.85)
    ax.text(cloud_x, cloud_y - 0.02, "Online\ngeneration\nservice", ha="center", va="center", fontsize=7.6)
    arrow(ax, (lx + 0.3, ly - lh / 2 + 0.1), (cloud_x - 0.85, cloud_y + 0.35), rad=0.15,
          text="HTTPS, no lock,\nno local accelerator", fontsize=7.8, text_dxy=(0.9, 0.5), color=C_GREY, lw=1.4)

    save(fig, "fig_5_3_process")


# ---------------------------------------------------------------------------
# fig_6_2_workflow  (vertical flowchart)
# ---------------------------------------------------------------------------
def fig_workflow():
    fig, ax = new_ax((7.8, 11.4), (-0.4, 8.2), (2.7, 20.5))

    cx = 4.0
    y = 19.7

    def stadium(cy, text, w=3.6, h=0.85, fc=C_GREEN_LT, ec=C_GREEN):
        box(ax, cx, cy, w, h, text, fc=fc, ec=ec, fontsize=9.6, rounding=0.42, lw=1.5)

    def proc(cy, text, w=4.4, h=0.85, fc=C_BLUE_LT, ec=C_BLUE, fontsize=9.2):
        box(ax, cx, cy, w, h, text, fc=fc, ec=ec, fontsize=fontsize, rounding=0.08, lw=1.4)

    stadium(y, "Input photograph"); y -= 1.15
    arrow(ax, (cx, y + 0.6), (cx, y + 0.15))
    proc(y, "Generate mesh (isolated\nsubprocess, accelerator lock)"); y -= 1.25
    arrow(ax, (cx, y + 0.62), (cx, y + 0.18))

    dq_y = y
    diamond(ax, cx, dq_y, 4.6, 1.1, "Quality gate:\nscore < 0.45?", fontsize=8.6)
    ax.plot([cx - 2.3, cx - 2.3, cx - 4.4 / 2 + 0.05], [dq_y, y + 1.9, y + 1.9], color=C_RED, lw=1.6, zorder=2)
    ax.annotate("", xy=(cx - 4.4 / 2 + 0.02, y + 1.9), xytext=(cx - 2.0, y + 1.9),
                arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=1.6))
    ax.text(cx - 2.85, dq_y + 0.75, "No", fontsize=8.4, color=C_RED, fontweight="bold")
    ax.text(cx - 3.55, y + 1.55, "re-roll seed,\nmax 3 attempts", fontsize=7.4, color=C_RED, style="italic")
    y -= 1.15
    arrow(ax, (cx, dq_y - 0.55), (cx, y + 0.42))
    ax.text(cx + 0.42, dq_y - 0.95, "Yes", fontsize=8.4, color=C_GREEN, fontweight="bold")

    proc(y, "Position-weld and\nnormalise mesh"); y -= 1.55
    arrow(ax, (cx, y + 1.28), (cx, y + 0.75))

    s1_h = 1.55
    box(ax, cx, y, 5.2, s1_h, "Stage 1: Topology repair", fc=C_ORANGE_LT, ec=C_ORANGE, fontsize=9.4, rounding=0.08, lw=1.5)
    ax.text(cx, y - 0.32, "voxel re-extraction → validate area ratio → floater removal",
             ha="center", va="center", fontsize=7.3)
    y -= 1.25
    arrow(ax, (cx, y - (s1_h / 2 - 0.75)), (cx, y - 1.0))
    y -= 1.15

    loop_top = y + 0.75
    stages6 = [
        "Stage 2: Render N views",
        "Stage 3: Detect (max fusion)",
        "Stage 4: Ground to per-vertex weights",
        "Stage 5: Refine (Laplacian + image + diffusion)",
    ]
    for s in stages6:
        proc(y, s, w=5.0, h=0.78, fontsize=8.4); y -= 1.0
        arrow(ax, (cx, y + 0.98), (cx, y + 0.42))

    dg_y = y
    diamond(ax, cx, dg_y, 4.9, 1.15, "Stage 6: Guard —\naccepted?", fontsize=8.4)
    y -= 1.55
    arrow(ax, (cx, dg_y - 0.58), (cx, y + 0.44))
    ax.text(cx + 0.4, dg_y - 0.8, "Yes", fontsize=8.2, color=C_GREEN, fontweight="bold")

    stage5_y = dg_y + 1.0 + 0.75
    ax.plot([cx - 2.9, cx - 2.9], [dg_y, stage5_y], color=C_RED, lw=1.6, zorder=2)
    ax.annotate("", xy=(cx - 2.5, stage5_y), xytext=(cx - 2.9, stage5_y),
                arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=1.6))
    ax.annotate("", xy=(cx - 2.9, dg_y), xytext=(cx - 2.45, dg_y),
                arrowprops=dict(arrowstyle="-", color=C_RED, lw=1.6))
    ax.text(cx - 3.5, (stage5_y + dg_y) / 2, "No — roll back,\nhalve step", fontsize=7.4,
             color=C_RED, style="italic", ha="center")

    loop_bottom = dg_y - 0.6
    ax.add_patch(mpatches.FancyBboxPatch((cx - 3.05, loop_bottom), 6.1, loop_top - loop_bottom,
                 boxstyle="round,pad=0", fc="none", ec=C_GREY, lw=1.1, ls="dashed", zorder=0))
    ax.text(cx - 2.9, loop_top - 0.05, "Outer iteration loop", ha="left", va="top", fontsize=8.0,
             style="italic", color=C_GREY, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))

    proc(y, "Select best iterate", w=3.9, h=0.75, fontsize=9.0); y -= 1.1
    arrow(ax, (cx, y + 0.62), (cx, y + 0.18))
    stadium(y, "Corrected mesh\n+ audit report", h=1.0, fc=C_GREEN_LT, ec=C_GREEN)

    save(fig, "fig_6_2_workflow")


# ---------------------------------------------------------------------------
# fig_7_3_generator_survey  (two-panel bar chart, real survey numbers)
# ---------------------------------------------------------------------------
def fig_generator_survey():
    # Loads scripts/generator_survey.py's measured output rather than
    # hardcoded numbers (see docs/reports/eval/generator_survey.csv), so this
    # figure is reproducible from the real mesh files under server/_jobs/
    # by a single recorded command, per Appendix A.
    import csv as _csv
    csv_path = _ROOT / "docs" / "reports" / "eval" / "generator_survey.csv"
    rows = list(_csv.DictReader(csv_path.open(encoding="utf-8")))
    gen_keys = ["shape-e", "tripo3d", "triposr"]
    gen_titles = ["Local\nfeed-forward", "Online\ncommercial", "Local\nsingle-image"]
    generators, floater_pct, components, median_genus, pct_genus_gt2 = [], [], [], [], []
    for key, title in zip(gen_keys, gen_titles):
        grp = [r for r in rows if r["generator"] == key]
        n = len(grp)
        generators.append(f"{title}\n(N={n})")
        genus_abs = np.abs(np.array([float(r["genus"]) for r in grp]))
        floater_pct.append(float(np.mean([float(r["floater_mass_pct"]) for r in grp])))
        components.append(float(np.mean([float(r["components"]) for r in grp])))
        median_genus.append(float(np.median(genus_abs)))
        pct_genus_gt2.append(float(100.0 * np.mean(genus_abs > 2)))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220)
    fig.patch.set_facecolor("white")
    x = np.arange(3)
    w = 0.36

    # Floater mass (%) and component count are different units, so each gets
    # its own axis — sharing one axis clipped the 9.4% bar against a scale
    # sized for the component counts (max 5.67).
    ax = axes[0]
    ax2 = ax.twinx()
    ax.set_facecolor(C_GREEN_LT); ax.patch.set_alpha(0.35)
    b1 = ax.bar(x - w / 2, floater_pct, width=w, color=C_GREEN, label="Mean floater mass (%)", zorder=3)
    b2 = ax2.bar(x + w / 2, components, width=w, color="#8fb99a", label="Mean components", zorder=3)
    for xi, v in zip(x - w / 2, floater_pct):
        ax.text(xi, v + 0.25, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    for xi, v in zip(x + w / 2, components):
        ax2.text(xi, v + 0.13, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(generators, fontsize=8.8)
    ax.set_title("Visible defects: floating fragments", fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean floater mass (%)", fontsize=8.8, color=C_GREEN)
    ax2.set_ylabel("Mean components", fontsize=8.8, color="#4c7a57")
    ax.set_ylim(0, max(floater_pct) * 1.35)
    ax2.set_ylim(0, max(components) * 1.35)
    ax.tick_params(axis="y", colors=C_GREEN)
    ax2.tick_params(axis="y", colors="#4c7a57")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right", framealpha=0.9)
    ax.spines[["top"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False)
    ax.text(0.02, 0.96, "problem largely solved", transform=ax.transAxes, fontsize=8.6,
             style="italic", color="#2f6b3f", va="top")

    ax = axes[1]
    ax.set_facecolor(C_RED_LT); ax.patch.set_alpha(0.35)
    ax.bar(x - w / 2, median_genus, width=w, color=C_RED, label="Median |genus|", zorder=3)
    ax.bar(x + w / 2, pct_genus_gt2, width=w, color="#e0a8a0", label="% with |genus| > 2", zorder=3)
    for xi, v in zip(x - w / 2, median_genus):
        ax.text(xi, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
    for xi, v in zip(x + w / 2, pct_genus_gt2):
        ax.text(xi, v + 1.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(generators, fontsize=8.8)
    ax.set_title("Invisible defects: spurious handles", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(pct_genus_gt2) * 1.32)
    ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    tripo3d_n = len([r for r in rows if r["generator"] == "tripo3d"])
    ax.annotate(f"commercial service shows\nno advantage (N = {tripo3d_n})", xy=(1, median_genus[1]),
                xytext=(1.55, median_genus[1] + 22), fontsize=8.4, color="#8a2f26",
                ha="center", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#8a2f26", lw=1.2))

    fig.tight_layout()
    save(fig, "fig_7_3_generator_survey")


if __name__ == "__main__":
    print("Generating diagram/chart figures ->", OUT)
    fig_evolution_timeline()
    fig_pipeline()
    fig_architecture()
    fig_dataflow()
    fig_process()
    fig_workflow()
    fig_generator_survey()
    print("Done.")
