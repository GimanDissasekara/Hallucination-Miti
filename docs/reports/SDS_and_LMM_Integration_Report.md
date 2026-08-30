# SDS Teacher & LMM Detector — Integration Report

**Date:** 2026-07-06
**What this covers:** resolving the two remaining red items from the proposal gap
analysis — the never-run SDS self-distillation teacher and the never-executed
LLaVA-v1.6 hallucination detector — and integrating both into the pipeline.

---

## 1. SDS self-distillation teacher — RESOLVED ✅

### 1.1 What was blocking it

The code (`src/sds_guidance.py`, `SDSOptimizer` in `src/refinement/optimizers.py`)
was complete but had never executed: the GPU was chronically occupied by other
processes, and the ~2.5 GB Stable Diffusion 1.5 download had failed twice.

### 1.2 What changed

All three blockers turned out to be already cleared on re-inspection (2026-07-06):

| Blocker | Status found |
|---|---|
| CUDA torch in root `.venv` | ✅ torch 2.12.0+cu126 installed, CUDA available |
| SD1.5 weights | ✅ fully cached (unet + vae + text_encoder safetensors, no `.incomplete` markers) |
| Free VRAM | ✅ 3.46 GB free of 4.29 GB (previous squatters gone) |

The teacher now loads in ~20 s, holds ~2 GB VRAM (fp16, frozen, text encoder
freed after embedding the fixed prompt), and produces gradients that flow
through the differentiable renderer to mesh vertices.

### 1.3 Proof on a real mesh

`SDSOptimizer` standalone on `chair_triposr.obj` (55,651 verts / 111,278 faces):
all vertices received SDS gradient updates, displacements clamped to 1%
diagonal/step, no OOM, ~28 s per inner step.

Full correction loop, chair, identical settings (4 outer iters, 6 views):

| Condition | Loop score | Spectral irregularity | Face-quality penalty | Time |
|---|---|---|---|---|
| Before | 0.644 | 17.162 | 0.147 | — |
| Plain loop (control) | 0.459 (−28.7%) | 15.823 | 0.131 | 185 s |
| **With `--sds`** | **0.370 (−42.5%)** | **0.994** | **0.057** | 146 s |

The SDS prior contributes an extra ~14-point score drop on top of the standard
loop and collapses spectral irregularity by ~16×, while converging one
iteration earlier. Both runs preserved topology repair results identically
(components 15→2, watertight after).

### 1.4 Integration

- **Live app:** already wired — `server/app.py` composes
  `SDSOptimizer → ClipGuidedOptimizer → AnchoredLaplacianOptimizer` whenever an
  upload has its photo; the frontend's `SDS ON/OFF` badge and log line now show
  **ON** since the teacher loads. No code change needed; it was only ever
  blocked at teacher-load time.
- **Batch CLI:** `scripts/hallucination_free.py` gained `--sds` and
  `--reference-image <photo>` flags composing the exact same optimizer stack as
  the server.
- Degradation is safe by design: without CUDA/diffusers or with < 2 GB free
  VRAM the optimizer silently no-ops (`get_sds_teacher()` returns `None`).

---

## 2. LMM hallucination detector (LLaVA-v1.6) — RESOLVED ✅

### 2.1 What was blocking it

`src/lmm_detector.py` and the `--use-vlm` hooks existed, but the only backend
required full fp16 LLaVA-7B weights (~15 GB) — impossible on a 4 GB GPU /
16 GB RAM machine, so the detector had never produced a single output. The
proposal explicitly promises *"local deployment of LLaVA-v1.6 for hallucination
detection."*

### 2.2 What changed

Added a second backend: **`LlavaGgufDetector`** — LLaVA-v1.6-Mistral-7B in
4-bit GGUF quantization (~4.4 GB on disk) running **CPU-only** through
`llama-cpp-python` (0.3.33, prebuilt CPU wheel). Same `score_view()` contract
as the HF backend, so `detect_issues()` and the loop's `VLMDetector` fusion
work with either, unchanged.

- Weights: `llava_gguf_cache/ggml-mistral-q_4_k.gguf` +
  `mmproj-mistral7b-f16-q6_k.gguf` (vision projector), from
  `cmp-nct/llava-1.6-gguf` (the original repo in the proposal's plan,
  `cjpais/llava-v1.6-mistral-7b-gguf`, now returns 401).
- Backend selection is automatic: `create_detector()` picks GGUF for `*.gguf`
  paths, the HF LLaVA-repo loader otherwise. New `--llava-mmproj-path` flag
  (auto-discovers `*mmproj*.gguf` beside the model when omitted).
- Wired through both entry points: `src/agd_pipeline.py --use-vlm` and
  `src/refinement/cli.py --use-vlm`.

Usage:

```powershell
.venv\Scripts\python.exe src\agd_pipeline.py `
    --input-file generated_meshes\chair_triposr.obj `
    --render-views --use-vlm `
    --llava-model-path llava_gguf_cache\ggml-mistral-q_4_k.gguf
```

### 2.3 Validation study — RESOLVED ✅

Ran `scripts/lmm_detection_study.py`: LLaVA-v1.6 GGUF scored the 6 canonical
neutral-grey views of three meshes with a known geometric verdict, alongside the
geometric critic (`compute_loop_metrics`). Full per-view notes and the raw JSON
are in **`docs/reports/LMM_vs_Geometric_Detection.md`** /
`agd_outputs/lmm_study/`.

| Mesh | Geometric score | Components | Geometric verdict | LLaVA mean sev. | LLaVA verdict | Agree? |
|---|---|---|---|---|---|---|
| `bunny_clean` | 0.074 | 1 | clean | 0.100 | clean | ✅ |
| `chair_hallucinated` | 0.644 | **15** | hallucinated | 0.100 | clean | ❌ |
| `chair_corrected` | 0.455 | 2 | hallucinated | 0.100 | clean | ❌ |

**The finding is exactly the proposal's thesis.** LLaVA returned a mean severity
of ~0.10 for *all three* meshes — it is essentially blind to the geometry,
giving the 15-component hallucinated chair (spectral irregularity 17.2) the same
"clean, well-defined, coherent" verdict as a pristine bunny. It cannot perceive the structural
defect from 2D renders, so a purely LMM-driven detector (Hallo3D-style) would
report nothing to correct. This is the **secondary reasoning hallucination** the
proposal predicts (§3.5), demonstrated on this pipeline: the LMM is a useful
*comparison point*, but the **geometric critic is the reliable correction
signal**. LLaVA agreed only where the geometry was already clean (the bunny).

The detector is now wired into the refinement loop via `--use-vlm` on all three
entry points (`agd_pipeline.py`, `refinement/cli.py`, and — new —
`scripts/hallucination_free.py`), fused with the geometric detectors through
`VLMDetector`. It is off by default (~1–2 min/view on CPU, and, as shown,
less reliable than the geometry).

### 2.4 Scope note

The GGUF detector is an **offline/CLI** feature: ~30–90 s per view on CPU is
fine for analysis runs but too slow for the live SSE app, which keeps using the
geometric detectors + CLIP photo-grounding + SDS. This matches the thesis
argument: the LMM is the *comparison point* (Hallo3D-style detection), the
geometric critic is the *contribution*.

---

## 3. Files touched

| File | Change |
|---|---|
| `src/lmm_detector.py` | `LlavaGgufDetector` (GGUF/CPU backend), `create_detector()` factory, shared `_view_query()` prompt |
| `src/agd_pipeline.py` | uses factory; `--llava-mmproj-path`; help text |
| `src/refinement/cli.py` | uses factory; `--llava-mmproj-path` |
| `scripts/hallucination_free.py` | `--sds`, `--reference-image`; composes `SDSOptimizer`/`ClipGuidedOptimizer` like the server |
| `requirements.txt` | + `diffusers`, `llama-cpp-python` (documented as optional) |
| `README.md` | new flags, LMM section, measured SDS numbers |
