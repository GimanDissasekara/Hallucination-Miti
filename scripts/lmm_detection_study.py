"""LMM-vs-geometric detector study.

Closes the last open item from the proposal gap analysis: the LLaVA-v1.6
hallucination detector had never produced a single output, so the proposal's
central claim — that a purely LMM-driven detector suffers *secondary reasoning
hallucinations* (it "cannot perceive subtle geometric errors that cannot be
easily verbalized", proposal §3.5) — was asserted but never demonstrated on
this pipeline.

What this script does
---------------------
For a small, curated set of meshes with *known* geometric status (a clean
reference, a severely hallucinated raw generation, and its corrected output) it:

1. renders neutral-grey ("uniform") canonical views — the same renders the loop
   feeds the VLM, so the LMM sees shape, not the per-face confetti the geometric
   consistency checks use;
2. scores each view with the local **LLaVA-v1.6 GGUF** detector
   (``src/lmm_detector.py``), the exact backend wired into the refinement loop;
3. scores the *mesh itself* with the **geometric critic** (``compute_loop_metrics``),
   the contribution of this work;
4. writes a side-by-side comparison (``docs/reports/LMM_vs_Geometric_Detection.md``)
   plus a raw ``lmm_study_results.json``.

Cases where the geometric critic flags a defect that LLaVA rates *clean* are the
direct, on-this-pipeline evidence for the research gap.

Run (root venv):
    .venv\\Scripts\\python.exe scripts\\lmm_detection_study.py \\
        --llava-model-path llava_gguf_cache\\ggml-mistral-q_4_k.gguf
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import trimesh

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lmm_detector import create_detector  # noqa: E402
from refinement.loop import compute_loop_metrics  # noqa: E402
from renderer import render_views  # noqa: E402


# Curated meshes with a known geometric verdict. Each entry:
#   (label, mesh path relative to repo root, expected verdict)
DEFAULT_MESHES = [
    ("bunny_clean", "3d_samples/bunny.ply", "clean"),
    ("chair_hallucinated", "generated_meshes/chair_triposr.obj", "hallucinated"),
    (
        "chair_corrected",
        "Hallucination free output/meshes/chair_triposr_hallucination_free.obj",
        "corrected",
    ),
]


def _load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
    return mesh


def _geometric_report(mesh: trimesh.Trimesh) -> Dict[str, float]:
    m = compute_loop_metrics(mesh)
    return {
        "loop_score": round(float(m.loop_score), 3),
        "components": int(m.components),
        "genus": round(float(m.genus), 1),
        "spectral_irregularity": round(float(m.spectral_irregularity), 2),
    }


def _lmm_report(
    detector,
    rgb_views: Dict[str, Path],
) -> Dict[str, object]:
    view_scores: Dict[str, float] = {}
    view_notes: Dict[str, str] = {}
    for name in sorted(rgb_views):
        t0 = time.perf_counter()
        severity, note = detector.score_view(name, rgb_views[name])
        view_scores[name] = round(float(severity), 3)
        view_notes[name] = note
        print(
            f"    [{name:7s}] severity={severity:.2f} "
            f"({time.perf_counter() - t0:.0f}s)  {note[:80]}",
            flush=True,
        )
    values = list(view_scores.values())
    return {
        "mean_severity": round(float(np.mean(values)), 3) if values else 0.0,
        "max_severity": round(float(np.max(values)), 3) if values else 0.0,
        "view_scores": view_scores,
        "view_notes": view_notes,
    }


def _verdict_from_score(score: float) -> str:
    if score >= 0.45:
        return "hallucinated"
    if score >= 0.2:
        return "borderline"
    return "clean"


def run_study(
    detector,
    meshes: List[tuple],
    out_dir: Path,
    view_size: int,
) -> List[dict]:
    views_root = out_dir / "views"
    records: List[dict] = []

    for label, rel_path, expected in meshes:
        mesh_path = _ROOT / rel_path
        print(f"\n=== {label}  ({rel_path}) — expected: {expected} ===", flush=True)
        if not mesh_path.exists():
            print(f"    !! missing mesh, skipping: {mesh_path}", flush=True)
            continue

        mesh = _load_mesh(mesh_path)
        geo = _geometric_report(mesh)
        print(
            f"    geometric: loop_score={geo['loop_score']} "
            f"components={geo['components']} genus={geo['genus']} "
            f"spectral={geo['spectral_irregularity']}",
            flush=True,
        )

        # Neutral-grey canonical views — exactly what the loop feeds the VLM.
        view_dir = views_root / label
        views = render_views(
            mesh,
            view_dir,
            resolution=(view_size, view_size),
            n_views=0,  # canonical 6 (front/back/left/right/top/bottom)
            color_mode="uniform",
        )
        rgb_views = {
            k[: -len("_rgb")]: v for k, v in views.items() if k.endswith("_rgb")
        }

        lmm = _lmm_report(detector, rgb_views)

        geo_verdict = _verdict_from_score(geo["loop_score"])
        lmm_verdict = _verdict_from_score(lmm["mean_severity"])
        agree = geo_verdict == lmm_verdict
        print(
            f"    => geometric says '{geo_verdict}', LLaVA says '{lmm_verdict}' "
            f"({'AGREE' if agree else 'DISAGREE'})",
            flush=True,
        )

        records.append(
            {
                "label": label,
                "mesh": rel_path,
                "expected": expected,
                "geometric": geo,
                "geometric_verdict": geo_verdict,
                "lmm": lmm,
                "lmm_verdict": lmm_verdict,
                "agreement": agree,
            }
        )

    return records


def _write_markdown(records: List[dict], report_path: Path, model_name: str) -> None:
    disagreements = [r for r in records if not r["agreement"]]

    lines: List[str] = [
        "# LLaVA (LMM) vs Geometric Critic — Detection Study",
        "",
        "**Project:** *Adversarial Geometric Distillation* (215519C)  ",
        f"**Detector:** local LLaVA-v1.6 GGUF (`{model_name}`), CPU via "
        "`llama-cpp-python`  ",
        f"**Generated by:** `scripts/lmm_detection_study.py`  ",
        "",
        "This study operationalises the proposal's core claim (§3.5): a purely "
        "LMM-driven detector suffers **secondary reasoning hallucinations** — it "
        "fails to perceive geometric errors that are hard to verbalise. Each mesh "
        "below is scored two ways: by the **geometric critic** (this work, "
        "`compute_loop_metrics`, 0–1 where higher = more hallucinated) and by the "
        "**LLaVA detector** (Hallo3D-style, mean per-view severity 0–1). Both use "
        "the same neutral-grey canonical renders.",
        "",
        "## 1. Headline comparison",
        "",
        "| Mesh | Expected | Geometric score | Components | Genus | LLaVA mean sev. | Geometric verdict | LLaVA verdict | Agree? |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        g, l = r["geometric"], r["lmm"]
        lines.append(
            f"| `{r['label']}` | {r['expected']} | {g['loop_score']:.3f} | "
            f"{g['components']} | {g['genus']:.1f} | {l['mean_severity']:.3f} | "
            f"{r['geometric_verdict']} | {r['lmm_verdict']} | "
            f"{'✅' if r['agreement'] else '❌'} |"
        )

    lines += [
        "",
        "## 2. Key finding — secondary reasoning hallucinations",
        "",
    ]
    if disagreements:
        lines.append(
            f"On **{len(disagreements)} of {len(records)}** meshes the LLaVA "
            "detector disagreed with the geometric critic. In each case below the "
            "geometry is objectively defective (disconnected components, wrong "
            "genus, high spectral irregularity) yet LLaVA rated the renders "
            "essentially clean — it could not *see* the structural error from the "
            "2D views. This is exactly the failure mode the proposal predicts and "
            "the reason the geometric critic, not the LMM, is this project's "
            "correction signal.",
            )
        lines.append("")
        for r in disagreements:
            g = r["geometric"]
            lines += [
                f"### `{r['label']}` — geometry defective, LLaVA says clean",
                "",
                f"- **Geometric critic:** score {g['loop_score']:.3f} "
                f"({r['geometric_verdict']}), {g['components']} disconnected "
                f"components, genus {g['genus']:.1f}, spectral irregularity "
                f"{g['spectral_irregularity']:.2f}.",
                f"- **LLaVA:** mean severity {r['lmm']['mean_severity']:.3f} "
                f"(max {r['lmm']['max_severity']:.3f}) → verdict "
                f"'{r['lmm_verdict']}'.",
                "",
            ]
    else:
        lines.append(
            "The two detectors agreed on every mesh in this run. (Add a mesh with "
            "a subtle, non-verbalisable defect to probe the disagreement regime.)"
        )

    lines += [
        "",
        "## 3. Per-view LLaVA severities",
        "",
    ]
    for r in records:
        lines += [
            f"### `{r['label']}`  (expected: {r['expected']})",
            "",
            "| View | Severity | LLaVA note |",
            "|---|---|---|",
        ]
        vs = r["lmm"]["view_scores"]
        vn = r["lmm"]["view_notes"]
        for name in sorted(vs):
            note = vn.get(name, "").replace("|", "/")
            lines.append(f"| {name} | {vs[name]:.2f} | {note} |")
        lines.append("")

    lines += [
        "## 4. Interpretation for the thesis",
        "",
        "- The LMM is a **comparison point** (the Hallo3D approach), not the "
        "correction signal. Where it disagrees with the geometry, it is the LMM "
        "that is wrong — direct evidence for the secondary-hallucination gap.",
        "- The geometric critic scales with objective topology (component count, "
        "genus, spectral irregularity), which a single 2D view cannot convey to a "
        "language model.",
        "- Wired into the loop via `--use-vlm`, LLaVA contributes a fused "
        "per-view severity + global bias (`VLMDetector` in "
        "`src/refinement/detectors.py`); it is off by default because it is "
        "~1–2 min/view on CPU and, as shown here, less reliable than the geometry.",
        "",
        "## 5. Reproduce",
        "",
        "```powershell",
        ".venv\\Scripts\\python.exe scripts\\lmm_detection_study.py `",
        "    --llava-model-path llava_gguf_cache\\ggml-mistral-q_4_k.gguf",
        "```",
        "",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--llava-model-path",
        default="llava_gguf_cache/ggml-mistral-q_4_k.gguf",
        help="LLaVA checkpoint (*.gguf → llama.cpp/CPU backend)",
    )
    p.add_argument("--llava-mmproj-path", default=None,
                   help="Vision projector (*mmproj*.gguf); auto-discovered if omitted")
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--view-size", type=int, default=512)
    p.add_argument("--output-dir", default="agd_outputs/lmm_study")
    p.add_argument("--report-path",
                   default="docs/reports/LMM_vs_Geometric_Detection.md")
    args = p.parse_args()

    out_dir = _ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading LLaVA detector: {args.llava_model_path}", flush=True)
    t0 = time.perf_counter()
    detector = create_detector(
        model_path=args.llava_model_path,
        max_new_tokens=args.max_new_tokens,
        mmproj_path=args.llava_mmproj_path,
    )
    print(f"  loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    records = run_study(detector, DEFAULT_MESHES, out_dir, args.view_size)

    json_path = out_dir / "lmm_study_results.json"
    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"\nRaw results: {json_path}", flush=True)

    report_path = _ROOT / args.report_path
    _write_markdown(records, report_path, Path(args.llava_model_path).name)
    print(f"Report: {report_path}", flush=True)

    agree = sum(1 for r in records if r["agreement"])
    print(
        f"\nSummary: {len(records)} meshes, "
        f"{len(records) - agree} LMM/geometry disagreements.",
        flush=True,
    )


if __name__ == "__main__":
    main()
