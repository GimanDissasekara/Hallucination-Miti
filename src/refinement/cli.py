"""CLI for the iterative refinement loop. v2.

Example
-------
python src/refinement/cli.py --input-file 3d_samples/mba1.obj ^
    --output-dir agd_outputs/loop_demo --render-views --num-views 24 ^
    --outer-iters 6 --use-cotangent

Notes
-----
* `.tri` is supported by `trimesh` in some setups; if it fails, use `.obj/.ply/.stl`.
* `--use-vlm` requires a local LLaVA model and will be much slower.
* Per-iteration metrics are written to `<output-dir>/loop_history.json`.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

import sys

import trimesh

# Allow running as `python refinement/cli.py` (script mode) as well as
# `python -m refinement.cli` (module mode).
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from critic import CriticConfig, build_critic

from refinement.loop import RefinementLoopConfig, run_refinement_loop
from refinement.optimizers import AnchoredLaplacianOptimizer, TaubinOptimizer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

SUPPORTED_EXTS = {".obj", ".ply", ".stl", ".tri"}


def _load_mesh(path: Path) -> Optional[trimesh.Trimesh]:
    mesh = trimesh.load(path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        geoms = list(mesh.geometry.values())
        if not geoms:
            return None
        mesh = trimesh.util.concatenate(geoms)
    return mesh


def main() -> None:
    p = argparse.ArgumentParser(description="Iterative AGD refinement loop (repair→render→detect→ground→refine)")
    p.add_argument("--input-file", required=True, help="Mesh file (.obj/.ply/.stl)")
    p.add_argument("--output-dir", default="agd_outputs/refinement_loop", help="Output folder")

    # Loop
    p.add_argument("--outer-iters", type=int, default=5, help="Number of repair→render→detect→refine rounds")
    p.add_argument("--no-early-stop", action="store_true", help="Disable convergence-based early stopping")
    p.add_argument("--score-tol", type=float, default=1e-3, help="Minimum score improvement to count as progress")
    p.add_argument("--patience", type=int, default=2, help="Stale iterations tolerated before early stop")
    p.add_argument("--no-keep-best", action="store_true", help="Return last iterate instead of best-scoring one")

    # Rendering
    p.add_argument("--render-views", action="store_true", help="Render multi-view PNGs each outer iter")
    p.add_argument("--view-size", type=int, default=256)
    p.add_argument("--num-views", type=int, default=0, help="0=canonical 6, else dense scan")
    p.add_argument("--view-method", choices=["fibonacci", "grid"], default="fibonacci")
    p.add_argument("--fov-deg", type=float, default=45.0)
    p.add_argument("--edge-threshold", type=float, default=0.35)

    # Detection
    p.add_argument("--consistency-threshold", type=float, default=0.85)
    p.add_argument("--sigma-deg", type=float, default=35.0,
                   help="Angular kernel width for all-pairs view consistency")
    p.add_argument("--no-janus", action="store_true", help="Disable mirrored opposite-view Janus check")
    p.add_argument("--janus-threshold", type=float, default=0.90)
    p.add_argument("--no-depth-anomaly", action="store_true",
                   help="Disable depth-tear / silhouette-fragmentation detection")

    # Grounding
    p.add_argument("--no-projection-grounding", action="store_true",
                   help="Use legacy directional mapping instead of z-buffer projection")
    p.add_argument("--projection-grid", type=int, default=96)
    p.add_argument("--view-extent", type=float, default=0.3)
    p.add_argument("--normal-threshold", type=float, default=0.2)
    p.add_argument("--top-fraction", type=float, default=0.1)
    p.add_argument("--expand-hops", type=int, default=1)

    # Topology repair
    p.add_argument("--no-repair", action="store_true", help="Disable topology repair stage")
    p.add_argument("--repair-every", type=int, default=0, help="Repair every N iters (0 = first iter only)")
    p.add_argument("--min-face-fraction", type=float, default=0.01,
                   help="Components below this face fraction are removed as floaters")
    p.add_argument("--no-fill-holes", action="store_true")

    # Optimizer (default anchored Laplacian)
    p.add_argument("--optimizer", choices=["anchored", "taubin"], default="anchored")
    p.add_argument("--inner-steps", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.15)
    p.add_argument("--lr-decay", type=float, default=0.9, help="LR decay per outer iteration")
    p.add_argument("--lambda-geo", type=float, default=0.7)
    p.add_argument("--lambda-distill", type=float, default=0.3)
    p.add_argument("--use-cotangent", action="store_true", help="Cotangent-weighted Laplacian smoothing")
    p.add_argument("--clamp-fraction", type=float, default=0.01,
                   help="Max per-step displacement as a fraction of bbox diagonal")
    p.add_argument("--adaptive-schedule", action="store_true",
                   help="Ramp energy weights denoise→fidelity across the loop")
    p.add_argument("--lambda-geo-end", type=float, default=0.35,
                   help="Final lambda_geo when --adaptive-schedule is set")
    p.add_argument("--lambda-distill-end", type=float, default=0.6,
                   help="Final lambda_distill when --adaptive-schedule is set")

    # Critic
    p.add_argument("--use-gnn", action="store_true")
    p.add_argument("--gnn-checkpoint", default=None)

    # VLM
    p.add_argument("--use-vlm", action="store_true")
    p.add_argument("--llava-model-path", default=None,
                   help="HF checkpoint dir, a quantized *.gguf file (CPU), or a "
                        "Claude model id (e.g. claude-opus-5) for the optional "
                        "API backend — billed per call, needs ANTHROPIC_API_KEY")
    p.add_argument("--llava-model-base", default=None)
    p.add_argument("--llava-mmproj-path", default=None,
                   help="Vision projector GGUF for a .gguf model "
                        "(default: auto-detect *mmproj*.gguf beside it)")
    p.add_argument("--llava-max-new-tokens", type=int, default=256)
    p.add_argument("--vlm-max-api-calls", type=int, default=200,
                   help="Hard cap on API calls for the Claude backend, so an "
                        "unattended run cannot spend beyond expectation")
    p.add_argument("--vlm-max-views", type=int, default=6,
                   help="Max views sent to the VLM per iteration")
    p.add_argument("--view-color-mode", choices=["hash", "uniform"], default=None,
                   help="RGB render coloring (default: uniform when --use-vlm "
                        "so the VLM sees shape not confetti, else hash)")

    args = p.parse_args()

    in_path = Path(args.input_file)
    if not in_path.exists():
        raise SystemExit(f"File not found: {in_path}")
    if in_path.suffix.lower() not in SUPPORTED_EXTS:
        raise SystemExit(f"Unsupported extension {in_path.suffix}. Supported: {sorted(SUPPORTED_EXTS)}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh = _load_mesh(in_path)
    if mesh is None:
        raise SystemExit("No geometry found in mesh")

    critic = build_critic(CriticConfig(use_gnn=args.use_gnn, gnn_checkpoint=args.gnn_checkpoint))

    detector = None
    if args.use_vlm:
        if not args.llava_model_path:
            raise SystemExit("--llava-model-path required when --use-vlm")
        from lmm_detector import create_detector
        detector = create_detector(
            model_path=args.llava_model_path,
            model_base=args.llava_model_base,
            max_new_tokens=args.llava_max_new_tokens,
            mmproj_path=args.llava_mmproj_path,
            max_api_calls=args.vlm_max_api_calls,
        )

    cfg = RefinementLoopConfig(
        outer_iters=args.outer_iters,
        render_views=bool(args.render_views),
        view_size=args.view_size,
        num_views=args.num_views,
        view_method=args.view_method,
        fov_deg=args.fov_deg,
        edge_threshold=args.edge_threshold,
        view_color_mode=args.view_color_mode
                        or ("uniform" if args.use_vlm else "hash"),
        consistency_threshold=args.consistency_threshold,
        sigma_deg=args.sigma_deg,
        use_janus=not args.no_janus,
        janus_threshold=args.janus_threshold,
        use_depth_anomaly=not args.no_depth_anomaly,
        projection_grounding=not args.no_projection_grounding,
        projection_grid=args.projection_grid,
        view_extent=args.view_extent,
        normal_threshold=args.normal_threshold,
        top_fraction=args.top_fraction,
        expand_hops=args.expand_hops,
        repair_topology=not args.no_repair,
        repair_every=args.repair_every,
        min_face_fraction=args.min_face_fraction,
        fill_holes=not args.no_fill_holes,
        early_stop=not args.no_early_stop,
        score_tol=args.score_tol,
        patience=args.patience,
        keep_best=not args.no_keep_best,
    )

    if args.optimizer == "taubin":
        opt = TaubinOptimizer(inner_steps=args.inner_steps)
    else:
        opt = AnchoredLaplacianOptimizer(
            inner_steps=args.inner_steps,
            lr=args.lr,
            lr_decay=args.lr_decay,
            lambda_geo=args.lambda_geo,
            lambda_distill=args.lambda_distill,
            use_cotangent=args.use_cotangent,
            clamp_fraction=args.clamp_fraction,
            adaptive_schedule=args.adaptive_schedule,
            lambda_geo_end=args.lambda_geo_end,
            lambda_distill_end=args.lambda_distill_end,
        )

    result = run_refinement_loop(
        mesh.copy(),
        out_dir,
        config=cfg,
        optimizer=opt,
        critic=critic,
        detector=detector,
    )

    out_mesh = out_dir / f"{in_path.stem}_agd{in_path.suffix}"
    result.mesh.export(out_mesh)

    logger.info(
        "Loop score %.4f → %.4f (best iter %d of %d run)",
        result.score_before, result.score_after,
        result.best_iteration, len(result.history),
    )
    if result.repair_report and result.repair_report.actions:
        rr = result.repair_report
        logger.info(
            "Topology repair: %s | components %d→%d | faces %d→%d",
            ",".join(rr.actions), rr.components_before, rr.components_after,
            rr.faces_before, rr.faces_after,
        )
    logger.info("Saved refined mesh → %s", out_mesh)


if __name__ == "__main__":
    main()
