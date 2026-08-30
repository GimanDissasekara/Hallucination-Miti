"""AGD pipeline — high-density multi-view scanning + accurate 3D error metrics.

New in v3
---------
* Dense camera scanning: --num-views 6..100+ via Fibonacci-sphere or grid
* Phong shading, perspective-correct depth, interpolated normals, edge maps
* Additional metrics: Angular Normal Error (°), Surface Roughness RMS, SSIM,
  Edge-IoU, and full multi-view aggregate (min/max/std/p5/p95 across all views)
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import trimesh

from critic import build_critic, CriticConfig
from grounding import build_region_weights, map_views_to_vertex_bias
from lmm_detector import detect_issues, create_detector
from optimizer import refine_mesh, remove_small_components
from renderer import render_views, render_views_simple
from view_consistency import check_view_consistency
from discriminator import compute_laplacian_metrics, compute_topology, hallucination_score
from geometry_metrics import compute_geometry_error_report, silhouette_iou
from config_env import get_path as _get_path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Windows consoles often default to cp1252, which cannot print the box-drawing
# characters used in the summary output.
import sys as _sys
for _stream in (_sys.stdout, _sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SUPPORTED_EXTS = {".obj", ".ply", ".stl"}
MAX_VERTICES   = 500_000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _iter_mesh_paths(input_dir: Path) -> Iterable[Path]:
    for path in sorted(input_dir.rglob("*")):
        if path.suffix.lower() in SUPPORTED_EXTS:
            yield path


def _load_mesh(path: Path) -> Optional[trimesh.Trimesh]:
    mesh = trimesh.load(path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        geoms = list(mesh.geometry.values())
        if not geoms:
            return None
        mesh = trimesh.util.concatenate(geoms)
    return mesh


def _analyse(mesh: trimesh.Trimesh):
    topo  = compute_topology(mesh)
    spec  = compute_laplacian_metrics(mesh, sample_fraction=1.0)
    score = hallucination_score(topo, spec)
    return topo, spec, score


def _extract_depth_paths(views: dict) -> dict:
    """Map view name -> depth PNG path from a render_views output dict."""
    return {k[:-len("_depth")]: v for k, v in views.items() if k.endswith("_depth")}


def _extract_silhouette_paths(views: dict) -> dict:
    """Map view name -> silhouette PNG path from a render_views output dict."""
    return {k[:-len("_silhouette")]: v for k, v in views.items() if k.endswith("_silhouette")}


def _extract_per_view_silhouette_ious(views_before: dict, views_after: dict) -> dict:
    """Per-view silhouette IoU between before/after renders (shape preservation)."""
    from PIL import Image

    sil_before = _extract_silhouette_paths(views_before)
    sil_after  = _extract_silhouette_paths(views_after)
    ious: dict = {}
    for name, path_b in sil_before.items():
        path_a = sil_after.get(name)
        if path_a is None:
            continue
        try:
            mask_b = np.asarray(Image.open(path_b).convert("L")) > 127
            mask_a = np.asarray(Image.open(path_a).convert("L")) > 127
        except Exception:
            continue
        ious[name] = silhouette_iou(mask_b, mask_a)
    return ious


def _header(text: str) -> None:
    bar = "─" * 60
    print(f"\n{bar}")
    print(f"  {text}")
    print(bar)


def _print_topo_row(label: str, topo, spec, score):
    print(f"  {label}")
    print(f"    score={score:.3f}  variance={spec['eigen_variance']:.5f}  "
          f"fiedler={spec['fiedler_value']:.5f}")
    print(f"    components={int(topo['components'])}  genus={topo['genus']:.1f}  "
          f"euler_char={topo['euler_char']:.1f}")


# ---------------------------------------------------------------------------
# Markdown report generation
# ---------------------------------------------------------------------------

def _arrow(delta: float, eps: float = 1e-9) -> str:
    if abs(delta) <= eps:
        return "→"
    return "↓" if delta < 0 else "↑"


def _flag(detected: bool, ok_label: str = "ok", bad_label: str = "detected") -> str:
    return f"⚠️ {bad_label}" if detected else f"✓ {ok_label}"


def _pct(before: float, after: float) -> str:
    if before is None or after is None or abs(before) < 1e-12:
        return "—"
    return f"{(after - before) / abs(before) * 100.0:+.1f}%"


def write_mesh_report(report_dir: Path, src_path: Path, out_name: str,
                      before, after, geo_report, args, elapsed,
                      floater_info=None) -> Path:
    """Write a per-mesh Markdown hallucination-mitigation report.

    `before`/`after` are (topo, spec, score) tuples; `geo_report` may be None.
    Returns the path of the written report.
    """
    report_dir.mkdir(parents=True, exist_ok=True)
    b_topo, b_spec, b_score = before
    a_topo, a_spec, a_score = after
    d_score = a_score - b_score
    d_var   = a_spec["eigen_variance"] - b_spec["eigen_variance"]
    ts      = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    n_views = getattr(args, "num_views", 0) or 6
    comps_b, comps_a = int(b_topo["components"]), int(a_topo["components"])

    # ── Verdict ──────────────────────────────────────────────────────────
    if abs(d_score) <= 0.005:
        if comps_a > 1 or a_topo["genus"] > 0.5:
            verdict = (f"**→ Score unchanged ({b_score:.3f} → {a_score:.3f}).** "
                       f"Remaining hallucinations are *topological* "
                       f"(genus={a_topo['genus']:.0f}, components={comps_a}). "
                       f"Vertex optimisation smooths surfaces but cannot close holes or "
                       f"merge disconnected bodies — topology-aware repair is the next lever.")
        else:
            verdict = f"**→ Score unchanged ({b_score:.3f} → {a_score:.3f}).**"
    elif d_score < 0:
        verdict = (f"**✅ Hallucination score reduced {b_score:.3f} → {a_score:.3f} "
                   f"({d_score:+.3f}).** Mitigation improved mesh quality.")
    else:
        verdict = (f"**⚠️ Hallucination score rose {b_score:.3f} → {a_score:.3f} "
                   f"({d_score:+.3f}).** Inspect optimiser settings.")

    L = [
        f"# Hallucination Mitigation Report — {src_path.name}",
        "",
        f"**Generated:** {ts}  ",
        f"**Source mesh:** `{src_path.name}`  ",
        f"**Refined output:** `{out_name}`  ",
        f"**Pipeline:** {args.iterations} iters · lr={args.lr} · {n_views} views "
        f"({getattr(args, 'view_method', 'fibonacci')}) · "
        f"floater-removal={'on' if args.remove_floaters else 'off'} · {elapsed:.1f}s",
        "",
        "---",
        "",
        "## 1. Summary Verdict",
        "",
        f"> {verdict}",
        "",
        "| Quantity | Before | After | Δ |",
        "|---|---|---|---|",
        f"| Hallucination score | {b_score:.3f} | {a_score:.3f} | {d_score:+.3f} {_arrow(d_score)} |",
        f"| Spectral variance | {b_spec['eigen_variance']:.5f} | {a_spec['eigen_variance']:.5f} | {d_var:+.5f} {_arrow(d_var)} |",
        f"| Fiedler value | {b_spec['fiedler_value']:.5f} | {a_spec['fiedler_value']:.5f} | — |",
        f"| Components | {comps_b} | {comps_a} | {comps_a - comps_b:+d} |",
        f"| Genus | {b_topo['genus']:.1f} | {a_topo['genus']:.1f} | {a_topo['genus'] - b_topo['genus']:+.1f} |",
        f"| Euler characteristic | {b_topo['euler_char']:.1f} | {a_topo['euler_char']:.1f} | {a_topo['euler_char'] - b_topo['euler_char']:+.1f} |",
        "",
        "## 2. Hallucination Detection — how each type was caught",
        "",
        "Computed on the **input mesh** to locate and classify hallucinations.",
        "",
        "| Hallucination type | Detector metric | Value | Flag |",
        "|---|---|---|---|",
        f"| Floaters / multi-body | topology components | {comps_b} | {_flag(comps_b > 1, 'single body')} |",
        f"| Topological holes / tunnels | genus | {b_topo['genus']:.1f} | {_flag(b_topo['genus'] > 0.5, 'genus-0')} |",
        f"| Non-manifold surface | euler characteristic | {b_topo['euler_char']:.1f} | {_flag(abs(b_topo['euler_char'] - 2) > 0.5, 'manifold')} |",
        f"| Surface noise / phantom geometry | spectral variance | {b_spec['eigen_variance']:.5f} | {_flag(b_spec['eigen_variance'] > 0.2, 'low-noise')} |",
    ]
    if geo_report is not None:
        L.append(f"| Jagged micro-geometry | local roughness RMS | "
                 f"{geo_report.roughness_rms:.5f} | {_flag(geo_report.roughness_rms > 0.01, 'low')} |")
    L += [
        "",
        "> Flags are heuristic triage thresholds, not hard pass/fail gates.",
        "",
    ]

    # ── Geometry change (original → refined) ─────────────────────────────
    if geo_report is not None:
        gr = geo_report
        L += [
            "## 3. Mitigation — Geometry Change (original → refined)",
            "",
            "| Metric | Value | Good direction |",
            "|---|---|---|",
            f"| Chamfer distance | {gr.cd:.6f} | ↓ |",
            f"| Hausdorff (HD95) | {gr.hd95:.6f} | ↓ |",
            f"| Normal consistency | {gr.ncs:.4f} | ↑ |",
            f"| Angular normal err (mean) | {gr.angular_mean_deg:.2f}° | ↓ |",
            f"| Angular normal err (p95) | {gr.angular_p95_deg:.2f}° | ↓ |",
            f"| Curvature (Wasserstein-1) | {gr.curvature_w1:.6f} | ↓ |",
            f"| Curvature mean | {gr.curvature_mean_before:.6f} → {gr.curvature_mean_after:.6f} "
            f"| {_pct(gr.curvature_mean_before, gr.curvature_mean_after)} |",
            "",
        ]
        if gr.view_metrics:
            sa = gr.scan_aggregate or {}
            n_eval = int(sa.get("n_views_evaluated", len(gr.view_metrics)))
            L += [
                f"## 4. Multi-view Shape Preservation ({n_eval} views)",
                "",
                "Before-vs-after renders — confirms refinement did **not** destroy valid shape.",
                "",
                "| Metric | Mean | Worst-case view |",
                "|---|---|---|",
                f"| Silhouette IoU (↑) | {gr.mean_silhouette_iou:.4f} | {sa.get('silhouette_iou_min', float('nan')):.4f} |",
                f"| SSIM (↑) | {gr.mean_ssim:.4f} | {sa.get('ssim_min', float('nan')):.4f} |",
                f"| Depth RMSE (↓) | {gr.mean_depth_rmse:.4f} | {sa.get('depth_rmse_max', float('nan')):.4f} |",
                f"| Edge IoU (↑) | {gr.mean_edge_iou:.4f} | {sa.get('edge_iou_min', float('nan')):.4f} |",
                "",
            ]

    # ── Mitigation applied ───────────────────────────────────────────────
    L += ["## 5. Mitigation Applied", ""]
    if floater_info is not None:
        fb, fa = floater_info
        L.append(f"- **Floater removal:** {fb:,} → {fa:,} faces ({fb - fa:,} floater faces dropped)")
    elif args.remove_floaters:
        L.append("- **Floater removal:** enabled — no small components found")
    else:
        L.append("- **Floater removal:** disabled")
    L.append(f"- **Vertex optimisation:** {args.iterations} iterations · lr={args.lr} · "
             f"λ_geo={args.lambda_geo} · λ_distill={args.lambda_distill}")
    if geo_report is not None and geo_report.curvature_mean_before > 0:
        L.append(f"- **Curvature:** {geo_report.curvature_mean_before:.6f} → "
                 f"{geo_report.curvature_mean_after:.6f} "
                 f"({_pct(geo_report.curvature_mean_before, geo_report.curvature_mean_after)})")
    L.append("")

    # ── Next steps ───────────────────────────────────────────────────────
    L += ["## 6. Recommended Next Steps", ""]
    if comps_a > 1:
        L.append(f"- {comps_a} components remain → run component-merging / floater repair.")
    if a_topo["genus"] > 0.5:
        L.append(f"- genus={a_topo['genus']:.0f} → apply hole-filling / topology repair "
                 f"(`src/refinement/repair.py`).")
    if abs(d_score) <= 0.005 and (comps_a > 1 or a_topo["genus"] > 0.5):
        L.append("- Score is topology-bound; vertex-only optimisation will not move it. "
                 "Prioritise topological repair before re-running.")
    else:
        L.append("- Surface metrics responded — try more `--iterations` or higher `--lr` "
                 "to push further.")
    L += [
        "",
        "---",
        f"*Auto-generated by `agd_pipeline.py` on {ts}.*",
        "",
    ]

    report_path = report_dir / f"{src_path.stem}_report.md"
    report_path.write_text("\n".join(L), encoding="utf-8")
    return report_path


def write_summary_report(report_dir: Path, rows: list, args) -> Path:
    """Write a batch-level Markdown summary linking every per-mesh report."""
    report_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    L = [
        "# AGD Batch Report",
        "",
        f"**Generated:** {ts}  ",
        f"**Meshes processed:** {len(rows)}  ",
        f"**Pipeline:** {args.iterations} iters · lr={args.lr}",
        "",
        "| Mesh | Score B→A | Verdict | CD | HD95 | NCS | Ang° | Rough | SSIM | Report |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        ds = r["score_after"] - r["score_before"]
        verdict = "→ unchanged" if abs(ds) <= 0.005 else ("✅ improved" if ds < 0 else "⚠️ worse")
        link = f"[report]({r['report_file']})" if r.get("report_file") else "—"
        L.append(
            f"| {r['mesh']} | {r['score_before']:.3f}→{r['score_after']:.3f} | {verdict} | "
            f"{r.get('chamfer_distance', float('nan')):.5f} | "
            f"{r.get('hausdorff_95pct', float('nan')):.5f} | "
            f"{r.get('normal_consistency', float('nan')):.3f} | "
            f"{r.get('angular_mean_deg', float('nan')):.2f} | "
            f"{r.get('roughness_rms', float('nan')):.5f} | "
            f"{r.get('mean_ssim', float('nan')):.4f} | {link} |"
        )
    L.append("")
    summary_path = report_dir / "_SUMMARY.md"
    summary_path.write_text("\n".join(L), encoding="utf-8")
    return summary_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run AGD refinement with accurate 3D error metrics")
    parser.add_argument("--input-dir",  default=None,
                        help="Folder with mesh files (default: MESH_DIR from .env)")
    parser.add_argument("--input-file", default=None,
                        help="Path to a single mesh file (overrides --input-dir)")
    parser.add_argument("--output-dir", default=None,
                        help="Folder to save refined meshes (default: AGD_OUTPUT_DIR from .env)")
    parser.add_argument("--iterations",  type=int,   default=10,   help="Optimization iterations")
    parser.add_argument("--lr",          type=float, default=0.15, help="Optimization step size")
    parser.add_argument("--lambda-geo",      type=float, default=0.7, help="Geometry loss weight")
    parser.add_argument("--lambda-distill",  type=float, default=0.3, help="Distillation loss weight")
    parser.add_argument("--top-fraction",    type=float, default=0.1, help="Top-fraction of vertices")
    parser.add_argument("--expand-hops",     type=int,   default=1,   help="Neighbor expansion hops")
    parser.add_argument("--use-gnn",         action="store_true")
    parser.add_argument("--gnn-checkpoint",  default=None)
    parser.add_argument("--render-views",    action="store_true", help="Render multi-view images")
    parser.add_argument("--view-size",       type=int,   default=256, help="View resolution")
    # ── Dense view scanning ──────────────────────────────────────────────
    parser.add_argument("--num-views",  type=int, default=0,
                        help="Number of camera views to render (0=use 6 canonical). "
                             "Typical: 6 (fast) / 36 (good) / 100 (dense scan)")
    parser.add_argument("--view-method", default="fibonacci",
                        choices=["fibonacci", "grid"],
                        help="Camera placement strategy for --num-views")
    parser.add_argument("--fov-deg",    type=float, default=45.0, help="Camera FOV degrees")
    parser.add_argument("--edge-threshold", type=float, default=0.35,
                        help="cos(θ) threshold for edge/curvature detection")
    parser.add_argument("--view-color-mode", choices=["hash", "uniform"], default=None,
                        help="RGB render coloring (default: uniform when "
                             "--use-vlm so the VLM sees shape not confetti, else hash)")
    # ── VLM / consistency ───────────────────────────────────────────────
    parser.add_argument("--use-vlm",         action="store_true")
    parser.add_argument("--llava-model-path",  default=None,
                        help="HF checkpoint dir, or a quantized *.gguf file "
                             "(runs on CPU via llama.cpp)")
    parser.add_argument("--llava-model-base",  default=None)
    parser.add_argument("--llava-mmproj-path", default=None,
                        help="Vision projector GGUF for a .gguf model "
                             "(default: auto-detect *mmproj*.gguf beside it)")
    parser.add_argument("--llava-max-new-tokens", type=int, default=256)
    parser.add_argument("--consistency-threshold", type=float, default=0.85)
    parser.add_argument("--view-extent",    type=float, default=0.3)
    parser.add_argument("--normal-threshold", type=float, default=0.2)
    parser.add_argument("--n-sample-pts",  type=int, default=6000,
                        help="Surface points for Chamfer/Hausdorff/NCS metrics")
    parser.add_argument("--skip-geometry-metrics", action="store_true",
                        help="Skip Chamfer/Hausdorff (faster, less accurate)")
    parser.add_argument("--remove-floaters", action="store_true",
                        help="Remove small disconnected components before refinement")
    parser.add_argument("--min-face-fraction", type=float, default=0.01,
                        help="Components below this face fraction count as floaters")
    parser.add_argument("--report-dir", default=None,
                        help="Folder for per-mesh Markdown reports "
                             "(default: <output-dir>/reports)")
    parser.add_argument("--no-report", action="store_true",
                        help="Disable Markdown report generation")
    args = parser.parse_args()

    # Resolve I/O locations from .env when not given explicitly on the CLI.
    if args.input_dir is None:
        args.input_dir = str(_get_path("MESH_DIR"))
    if args.output_dir is None:
        args.output_dir = str(_get_path("AGD_OUTPUT_DIR"))

    if args.use_vlm and not args.render_views:
        raise SystemExit("--use-vlm requires --render-views")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report_dir    = Path(args.report_dir) if args.report_dir else output_dir / "reports"
    write_reports = not args.no_report

    # Single-file mode
    if args.input_file:
        single = Path(args.input_file)
        if not single.exists():
            raise SystemExit(f"File not found: {single}")
        if single.suffix.lower() not in SUPPORTED_EXTS:
            raise SystemExit(f"Unsupported format '{single.suffix}'. Supported: {SUPPORTED_EXTS}")
        paths = [single]
    else:
        input_dir = Path(args.input_dir)
        paths = list(_iter_mesh_paths(input_dir))
        if not paths:
            raise SystemExit(f"No meshes found in {input_dir}")

    critic = build_critic(CriticConfig(
        use_gnn=args.use_gnn,
        gnn_checkpoint=args.gnn_checkpoint,
    ))

    detector = None
    if args.use_vlm:
        if not args.llava_model_path:
            raise SystemExit("--llava-model-path required with --use-vlm")
        detector = create_detector(
            model_path=args.llava_model_path,
            model_base=args.llava_model_base,
            max_new_tokens=args.llava_max_new_tokens,
            mmproj_path=args.llava_mmproj_path,
        )

    print(f"\n{'═'*62}")
    print(f"  AGD Pipeline — {len(paths)} meshes  │  {args.iterations} iters  │  lr={args.lr}")
    print(f"{'═'*62}")

    summary_rows = []  # for final table

    for path in paths:
        _header(path.name)
        t0 = time.perf_counter()

        mesh = _load_mesh(path)
        if mesh is None:
            print("  [SKIP] No geometry found.")
            continue
        if mesh.vertices.shape[0] > MAX_VERTICES:
            print(f"  [SKIP] {mesh.vertices.shape[0]:,} vertices > limit {MAX_VERTICES:,}")
            continue

        print(f"  Loaded: {mesh.vertices.shape[0]:,} verts, {mesh.faces.shape[0]:,} faces")

        floater_info = None
        if args.remove_floaters:
            cleaned = remove_small_components(mesh, min_face_fraction=args.min_face_fraction)
            if cleaned is not mesh:
                floater_info = (int(mesh.faces.shape[0]), int(cleaned.faces.shape[0]))
                print(f"  Floater removal: {mesh.faces.shape[0]:,} -> {cleaned.faces.shape[0]:,} faces")
                mesh = cleaned

        # ── Before analysis ──────────────────────────────────────────────
        before_topo, before_spec, before_score = _analyse(mesh)
        _print_topo_row("BEFORE", before_topo, before_spec, before_score)

        # Keep a copy of original vertices for geometry metric comparison
        original_vertices = mesh.vertices.copy()

        # ── Render before views ───────────────────────────────────────────
        views_before: dict = {}
        if args.render_views:
            view_dir_before = output_dir / "views" / path.stem / "before"
            n_views_arg = getattr(args, "num_views", 0)
            view_method_arg = getattr(args, "view_method", "fibonacci")
            logger.info("Rendering %s views (n=%d, method=%s) …",
                        "dense" if n_views_arg > 0 else "canonical-6",
                        n_views_arg or 6, view_method_arg)
            color_mode_arg = args.view_color_mode or (
                "uniform" if args.use_vlm else "hash")
            views_before = render_views(
                mesh, view_dir_before,
                resolution=(args.view_size, args.view_size),
                n_views=n_views_arg,
                view_method=view_method_arg,
                fov_deg=getattr(args, "fov_deg", 45.0),
                edge_threshold=getattr(args, "edge_threshold", 0.35),
                color_mode=color_mode_arg,
            )
            # Also get simple RGB dict for view-consistency check
            rgb_views = {k.replace("_rgb", ""): v
                         for k, v in views_before.items() if k.endswith("_rgb")}
            if rgb_views:
                consistency = check_view_consistency(
                    rgb_views,
                    similarity_threshold=args.consistency_threshold,
                    depth_paths=_extract_depth_paths(views_before),
                    silhouette_paths=_extract_silhouette_paths(views_before))
                bias_weights = map_views_to_vertex_bias(
                    mesh, consistency.view_scores,
                    view_extent=args.view_extent,
                    normal_threshold=args.normal_threshold,
                )
            else:
                bias_weights = None

            global_bias = 0.0
            if args.use_vlm and detector is not None and rgb_views:
                detection   = detect_issues(rgb_views, detector=detector)
                global_bias = detection.global_bias
                lmm_bias    = map_views_to_vertex_bias(
                    mesh, detection.view_scores,
                    view_extent=args.view_extent,
                    normal_threshold=args.normal_threshold,
                )
                bias_weights = (
                    lmm_bias if bias_weights is None
                    else np.maximum(bias_weights, lmm_bias)
                )
        else:
            bias_weights = None
            global_bias  = 0.0

        # ── Critic & weights ─────────────────────────────────────────────
        scores       = critic.score(mesh)
        weights      = build_region_weights(
            mesh, scores,
            top_fraction=args.top_fraction,
            expand_hops=args.expand_hops,
            global_bias=global_bias,
            bias_weights=bias_weights,
        )

        # ── Refine ───────────────────────────────────────────────────────
        # Work on a copy so we can compare with original
        mesh_copy = mesh.copy()
        refined   = refine_mesh(
            mesh_copy, weights=weights,
            iterations=args.iterations,
            lr=args.lr,
            lambda_geo=args.lambda_geo,
            lambda_distill=args.lambda_distill,
        )

        # Restore original mesh (refine_mesh modifies in-place) for metric comparison
        mesh_original = trimesh.Trimesh(
            vertices=original_vertices,
            faces=mesh.faces.copy(),
            process=False,
        )

        # ── After analysis ───────────────────────────────────────────────
        after_topo, after_spec, after_score = _analyse(refined)
        _print_topo_row("AFTER ", after_topo, after_spec, after_score)

        delta_score    = after_score - before_score
        delta_variance = after_spec["eigen_variance"] - before_spec["eigen_variance"]
        sign_score = "↓" if delta_score < 0 else ("↑" if delta_score > 0 else "→")
        print(f"  Δ score={delta_score:+.3f}{sign_score}  "
              f"Δ variance={delta_variance:+.5f}")

        # ── Render after views & compute geometry error metrics ───────────
        geo_report = None
        views_after: dict = {}

        if not args.skip_geometry_metrics:
            if args.render_views:
                view_dir_after = output_dir / "views" / path.stem / "after"
                views_after = render_views(
                    refined, view_dir_after,
                    resolution=(args.view_size, args.view_size),
                    n_views=getattr(args, "num_views", 0),
                    view_method=getattr(args, "view_method", "fibonacci"),
                    fov_deg=getattr(args, "fov_deg", 45.0),
                    edge_threshold=getattr(args, "edge_threshold", 0.35),
                    # must match the before-render (SSIM compares the two)
                    color_mode=args.view_color_mode or (
                        "uniform" if args.use_vlm else "hash"),
                )

            print("  Computing geometry error metrics …")
            geo_report = compute_geometry_error_report(
                mesh_original, refined,
                views_before=views_before if args.render_views else None,
                views_after=views_after  if args.render_views else None,
                n_surface_points=args.n_sample_pts,
            )
            print(geo_report.summary_str())

        # ── Export ───────────────────────────────────────────────────────
        out_path = output_dir / f"{path.stem}_agd{path.suffix}"
        refined.export(out_path)

        elapsed = time.perf_counter() - t0
        print(f"  Saved → {out_path.name}  [{elapsed:.1f}s]")

        # ── Per-mesh Markdown report ──────────────────────────────────────
        report_file = ""
        if write_reports:
            report_path = write_mesh_report(
                report_dir, path, out_path.name,
                (before_topo, before_spec, before_score),
                (after_topo,  after_spec,  after_score),
                geo_report, args, elapsed, floater_info=floater_info,
            )
            report_file = report_path.name
            print(f"  Report → {report_path}")

        # Accumulate summary row
        row = {
            "mesh":           path.name,
            "score_before":   before_score,
            "score_after":    after_score,
            "var_before":     before_spec["eigen_variance"],
            "var_after":      after_spec["eigen_variance"],
            "report_file":    report_file,
        }
        if geo_report:
            row.update(geo_report.to_dict())
        summary_rows.append(row)

    # ── Final summary table ───────────────────────────────────────────────
    print(f"\n{'═'*62}")
    print("  FINAL SUMMARY")
    print(f"{'═'*62}")
    fmt_hdr = (f"  {'Mesh':<28} {'Score B→A':>10} {'CD':>9} {'HD95':>8} "
               f"{'NCS':>6} {'Ang°':>7} {'Rough':>7} {'SSIM':>6}")
    print(fmt_hdr)
    print("  " + "─" * 82)
    for row in summary_rows:
        cd   = row.get("chamfer_distance",   float("nan"))
        hd95 = row.get("hausdorff_95pct",    float("nan"))
        ncs  = row.get("normal_consistency", float("nan"))
        ang  = row.get("angular_mean_deg",   float("nan"))
        rgh  = row.get("roughness_rms",      float("nan"))
        ssim = row.get("mean_ssim",          float("nan"))
        print(
            f"  {row['mesh']:<28} "
            f"{row['score_before']:.3f}→{row['score_after']:.3f}  "
            f"{cd:>9.5f}  {hd95:>8.5f}  {ncs:>6.3f}  "
            f"{ang:>7.2f}  {rgh:>7.5f}  {ssim:>6.4f}"
        )
    print()

    # ── Batch Markdown summary ────────────────────────────────────────────
    if write_reports and summary_rows:
        summary_path = write_summary_report(report_dir, summary_rows, args)
        print(f"  Reports folder: {report_dir}")
        print(f"  Batch summary:  {summary_path}\n")


if __name__ == "__main__":
    main()
