"""Hallucination-free orchestrator.

End-to-end: take TripoSR-generated (hallucinated) meshes, run the *improved*
iterative correction loop on each — repair → render → detect → ground → refine,
now with periodic topology repair, aggressive hole/genus closing and an adaptive
denoise→fidelity energy schedule — and save the corrected, hallucination-free
meshes (plus per-model metrics and a manifest the React frontend reads) into a
dedicated **"Hallucination free output"** folder.

Run (EXP_06 root venv):
    .venv\\Scripts\\python.exe scripts\\hallucination_free.py ^
        --num-views 12 --outer-iters 6

By default it processes every mesh in MESH_DIR (.env -> generated_meshes/).
Use --input-file to correct a single selected 3D model.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

import trimesh

# ── Make src/ importable regardless of CWD ──────────────────────────────────
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config_env import get_path  # noqa: E402
from critic import CriticConfig, build_critic  # noqa: E402
from refinement.loop import (  # noqa: E402
    RefinementLoopConfig,
    run_refinement_loop,
)
from refinement.optimizers import (  # noqa: E402
    AnchoredLaplacianOptimizer,
    ClipGuidedOptimizer,
    CompositeOptimizer,
    SDSOptimizer,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("hallucination_free")

SUPPORTED_EXTS = {".obj", ".ply", ".stl"}
DEFAULT_OUTPUT_DIRNAME = "Hallucination free output"


def _load_mesh(path: Path) -> Optional[trimesh.Trimesh]:
    mesh = trimesh.load(path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        geoms = list(mesh.geometry.values())
        if not geoms:
            return None
        mesh = trimesh.util.concatenate(geoms)
    return mesh


def _gather_inputs(args) -> List[Path]:
    if args.input_file:
        return [Path(args.input_file)]
    in_dir = Path(args.input_dir) if args.input_dir else get_path("MESH_DIR")
    if not in_dir.exists():
        raise SystemExit(f"Input dir not found: {in_dir}")
    files = sorted(
        p for p in in_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS
    )
    if not files:
        raise SystemExit(f"No meshes ({sorted(SUPPORTED_EXTS)}) found in {in_dir}")
    return files


def _build_config(args) -> RefinementLoopConfig:
    return RefinementLoopConfig(
        outer_iters=args.outer_iters,
        render_views=not args.no_render,
        view_size=args.view_size,
        num_views=args.num_views,
        # When the LLaVA VLM judges the RGB renders it must see actual shape,
        # not the per-face confetti the shape-only consistency checks use —
        # so force neutral-grey "uniform" coloring whenever --use-vlm is on.
        view_color_mode="uniform" if args.use_vlm else "hash",
        # Topology repair — run it periodically so geometry refinement and
        # structural repair reinforce each other (not just on iter 0).
        repair_topology=True,
        repair_every=max(0, args.repair_every),
        min_face_fraction=args.min_face_fraction,
        fill_holes=True,
        early_stop=not args.no_early_stop,
        patience=args.patience,
        keep_best=True,
        save_history=True,
        # Photo-grounded detection (ImageReferenceDetector), same as the live app.
        reference_image=Path(args.reference_image) if args.reference_image else None,
    )


def _build_vlm_detector(args):
    """Build the optional local LLaVA detector (GGUF/CPU or HF backend).

    Returns ``None`` when ``--use-vlm`` is off, so the loop keeps running with
    the fast geometric detectors only. The heavy model is loaded exactly once
    here and reused across every mesh in the batch.
    """
    if not args.use_vlm:
        return None
    if not args.llava_model_path:
        raise SystemExit("--llava-model-path is required when --use-vlm is set")
    from lmm_detector import create_detector

    logger.info("Loading LLaVA detector (%s) — first load can take ~10 s …",
                Path(args.llava_model_path).name)
    return create_detector(
        model_path=args.llava_model_path,
        model_base=args.llava_model_base,
        max_new_tokens=args.llava_max_new_tokens,
        mmproj_path=args.llava_mmproj_path,
    )


def _build_optimizer(args):
    laplacian = AnchoredLaplacianOptimizer(
        inner_steps=args.inner_steps,
        lr=args.lr,
        lr_decay=args.lr_decay,
        lambda_geo=args.lambda_geo,
        lambda_distill=args.lambda_distill,
        use_cotangent=True,
        clamp_fraction=args.clamp_fraction,
        adaptive_schedule=True,            # denoise early → lock shape late
        lambda_geo_end=args.lambda_geo_end,
        lambda_distill_end=args.lambda_distill_end,
    )
    # Same composition as the live backend (server/app.py::_correct): SDS
    # (generic real-object prior) -> CLIP (this specific photo) -> anchored
    # Laplacian smoothing. Each guidance optimizer degrades to a no-op if its
    # backend (CUDA/diffusers/CLIP) is unavailable, so composing is always safe.
    guidance = []
    if args.sds:
        guidance.append(SDSOptimizer())
    if args.reference_image:
        guidance.append(ClipGuidedOptimizer(reference_image=Path(args.reference_image)))
    if guidance:
        return CompositeOptimizer(optimizers=[*guidance, laplacian])
    return laplacian


def _write_report(report_path: Path, name: str, result, seconds: float) -> None:
    mb, ma = result.metrics_before, result.metrics_after
    rr = result.repair_report
    drop = result.score_before - result.score_after
    pct = (100.0 * drop / result.score_before) if result.score_before > 1e-9 else 0.0
    verdict = "✅ hallucination reduced" if drop > 1e-3 else "→ already clean / unchanged"

    lines = [
        f"# Hallucination-free report — `{name}`",
        "",
        f"**Verdict:** {verdict}  (loop score {result.score_before:.3f} → "
        f"{result.score_after:.3f}, **{pct:+.1f}%**)",
        f"**Best iteration:** {result.best_iteration}   "
        f"**Iterations run:** {len(result.history)}   **Time:** {seconds:.1f}s",
        "",
        "## Before → After",
        "",
        "| Metric | Before | After |",
        "|---|---|---|",
    ]
    if mb and ma:
        lines += [
            f"| Loop score | {mb.loop_score:.3f} | {ma.loop_score:.3f} |",
            f"| Components | {mb.components} | {ma.components} |",
            f"| Genus | {mb.genus:.1f} | {ma.genus:.1f} |",
            f"| Spectral irregularity | {mb.spectral_irregularity:.3f} | "
            f"{ma.spectral_irregularity:.3f} |",
            f"| Face-quality penalty | {mb.quality_penalty:.3f} | "
            f"{ma.quality_penalty:.3f} |",
        ]
    if rr:
        lines += [
            "",
            "## Structural repair",
            "",
            f"- Actions: {', '.join(rr.actions) if rr.actions else 'none'}",
            f"- Components: {rr.components_before} → {rr.components_after}",
            f"- Genus: {rr.genus_before:.1f} → {rr.genus_after:.1f}",
            f"- Faces: {rr.faces_before} → {rr.faces_after}",
            f"- Vertices: {rr.vertices_before} → {rr.vertices_after}",
            f"- Watertight after: {rr.watertight_after}",
        ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _model_record(name, src_name, corrected_name, result, seconds) -> dict:
    mb, ma = result.metrics_before, result.metrics_after
    rr = result.repair_report
    return {
        "name": name,
        "original_mesh": src_name,
        "corrected_mesh": corrected_name,
        "score_before": result.score_before,
        "score_after": result.score_after,
        "best_iteration": result.best_iteration,
        "iterations": len(result.history),
        "seconds": round(seconds, 2),
        "metrics_before": asdict(mb) if mb else None,
        "metrics_after": asdict(ma) if ma else None,
        "repair": rr.to_dict() if rr else None,
        "history": [asdict(r) for r in result.history],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", default=None, help="Folder of meshes (default: .env MESH_DIR)")
    p.add_argument("--input-file", default=None, help="Correct a single selected mesh")
    p.add_argument("--output-dir", default=None,
                   help=f'Output folder (default: "{DEFAULT_OUTPUT_DIRNAME}")')
    p.add_argument("--frontend-public", default=None,
                   help="Also copy meshes + manifest into this React public/outputs dir")

    # Loop / correction
    p.add_argument("--outer-iters", type=int, default=6)
    p.add_argument("--repair-every", type=int, default=2,
                   help="Run topology repair every N iters (0 = first iter only)")
    p.add_argument("--min-face-fraction", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--no-early-stop", action="store_true")

    # Rendering / detection
    p.add_argument("--num-views", type=int, default=12, help="0 = canonical 6 views")
    p.add_argument("--view-size", type=int, default=256)
    p.add_argument("--no-render", action="store_true",
                   help="Skip rendering (critic-only grounding; faster, more robust)")

    # Optimizer
    p.add_argument("--inner-steps", type=int, default=6)
    p.add_argument("--lr", type=float, default=0.18)
    p.add_argument("--lr-decay", type=float, default=0.9)
    p.add_argument("--lambda-geo", type=float, default=0.8)
    p.add_argument("--lambda-distill", type=float, default=0.2)
    p.add_argument("--lambda-geo-end", type=float, default=0.35)
    p.add_argument("--lambda-distill-end", type=float, default=0.6)
    p.add_argument("--clamp-fraction", type=float, default=0.01)

    # Guidance (same optimizers the live app composes)
    p.add_argument("--sds", action="store_true",
                   help="Add the SDS diffusion prior (needs CUDA + ~2 GB free "
                        "VRAM for the SD1.5 teacher; silently no-ops otherwise)")
    p.add_argument("--reference-image", default=None,
                   help="Source photo for photo-grounded detection + CLIP "
                        "correction (single --input-file runs only)")

    # LMM (LLaVA) detector — optional, slow, CPU-friendly via GGUF. Adds a
    # local multimodal model to the detection stage (the Hallo3D-style signal),
    # fused with the geometric detectors inside the loop.
    p.add_argument("--use-vlm", action="store_true",
                   help="Add the local LLaVA hallucination detector to the "
                        "loop's detection stage (much slower; ~1–2 min/view "
                        "on CPU). Forces uniform grey renders.")
    p.add_argument("--llava-model-path", default=None,
                   help="Path to the LLaVA checkpoint. A *.gguf file selects "
                        "the quantized llama.cpp/CPU backend; anything else "
                        "uses the HF LLaVA loader.")
    p.add_argument("--llava-model-base", default=None,
                   help="Base model for HF LoRA LLaVA checkpoints (ignored for GGUF)")
    p.add_argument("--llava-mmproj-path", default=None,
                   help="GGUF vision projector (*mmproj*.gguf); auto-discovered "
                        "beside the model when omitted")
    p.add_argument("--llava-max-new-tokens", type=int, default=128)
    p.add_argument("--vlm-max-views", type=int, default=6,
                   help="Max views sent to the VLM per iteration (subsampled)")

    args = p.parse_args()
    if args.reference_image and not args.input_file:
        raise SystemExit("--reference-image requires --input-file "
                         "(one photo matches one mesh)")

    out_dir = Path(args.output_dir) if args.output_dir else (_ROOT / DEFAULT_OUTPUT_DIRNAME)
    out_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir = out_dir / "meshes"
    reports_dir = out_dir / "reports"
    work_dir = out_dir / "_work"
    for d in (meshes_dir, reports_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    inputs = _gather_inputs(args)
    logger.info("Correcting %d mesh(es) → %s", len(inputs), out_dir)

    cfg = _build_config(args)

    # Build the optional LLaVA detector once and wrap it into the loop's
    # detector set (fused with the geometric detectors). Loading the model per
    # mesh would be wasteful, so it is created here and shared across the batch.
    vlm_detector = _build_vlm_detector(args)
    loop_detectors = None
    if vlm_detector is not None:
        from refinement.loop import _default_detectors  # noqa: E402

        loop_detectors = _default_detectors(cfg, vlm_detector)
        for d in loop_detectors:
            if getattr(d, "name", "") == "vlm":
                d.max_views = args.vlm_max_views

    records: List[dict] = []

    for in_path in inputs:
        name = in_path.stem
        logger.info("──────── %s ────────", name)
        mesh = _load_mesh(in_path)
        if mesh is None:
            logger.warning("No geometry in %s — skipping", in_path)
            continue

        critic = build_critic(CriticConfig())
        optimizer = _build_optimizer(args)

        t0 = time.perf_counter()
        result = run_refinement_loop(
            mesh.copy(),
            work_dir / name,
            config=cfg,
            optimizer=optimizer,
            critic=critic,
            detectors=loop_detectors,
        )
        seconds = time.perf_counter() - t0

        # Save corrected (hallucination-free) mesh + a copy of the original.
        corrected_name = f"{name}_hallucination_free.obj"
        original_name = f"{name}_original{in_path.suffix.lower()}"
        result.mesh.export(meshes_dir / corrected_name)
        try:
            shutil.copy2(in_path, meshes_dir / original_name)
        except Exception:
            original_name = ""

        _write_report(reports_dir / f"{name}_report.md", name, result, seconds)
        records.append(
            _model_record(name, original_name, corrected_name, result, seconds)
        )
        logger.info(
            "  %s: score %.3f → %.3f  | components %s→%s | %.1fs",
            name, result.score_before, result.score_after,
            result.metrics_before.components if result.metrics_before else "?",
            result.metrics_after.components if result.metrics_after else "?",
            seconds,
        )

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pipeline": ["TripoSR", "render", "detect", "correct-loop", "save"],
        "output_dir": str(out_dir),
        "count": len(records),
        "models": records,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    _write_summary(reports_dir / "_SUMMARY.md", records)

    # Optionally mirror into the React app so it can serve the meshes.
    if args.frontend_public:
        _export_to_frontend(Path(args.frontend_public), meshes_dir, manifest)

    logger.info("Done. %d corrected mesh(es) in %s", len(records), meshes_dir)
    logger.info("Manifest: %s", out_dir / "manifest.json")


def _write_summary(path: Path, records: List[dict]) -> None:
    lines = [
        "# Hallucination-free batch summary",
        "",
        "| Model | Score B→A | Components B→A | Genus B→A | Report |",
        "|---|---|---|---|---|",
    ]
    for r in records:
        mb, ma = r.get("metrics_before") or {}, r.get("metrics_after") or {}
        lines.append(
            f"| {r['name']} | {r['score_before']:.3f} → {r['score_after']:.3f} "
            f"| {mb.get('components','?')} → {ma.get('components','?')} "
            f"| {mb.get('genus',0):.1f} → {ma.get('genus',0):.1f} "
            f"| [{r['name']}]({r['name']}_report.md) |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _export_to_frontend(public_dir: Path, meshes_dir: Path, manifest: dict) -> None:
    outputs = public_dir / "outputs"
    mesh_out = outputs / "meshes"
    mesh_out.mkdir(parents=True, exist_ok=True)
    for r in manifest["models"]:
        for key in ("corrected_mesh", "original_mesh"):
            fn = r.get(key)
            if fn and (meshes_dir / fn).exists():
                shutil.copy2(meshes_dir / fn, mesh_out / fn)
    (outputs / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    logger.info("Mirrored outputs into frontend: %s", outputs)


if __name__ == "__main__":
    main()
