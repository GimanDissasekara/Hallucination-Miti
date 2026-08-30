# Proposal Gap Analysis & 3-Day Completion Plan

**Proposal:** *Adversarial Geometric Distillation Based Mitigating Hallucinations in 3D Model Generation* (215519C)
**Date of analysis:** 2026-07-06 · **Deadline:** 3 days of development remaining

---

## 1. Verdict — how complete is the project?

**Roughly 80% of the proposal is implemented and working. The system itself (the hard part) is done.**
What remains is mostly **evidence**, not engineering: the LMM detector has never actually been run,
the evaluation was never executed on the promised datasets, and the SDS teacher is written but untested.
All three are closable (or defensibly documentable) in 3 days.

| Proposal requirement | Status | Evidence |
|---|---|---|
| **Obj 1** — Literature review on geometric hallucinations | ✅ Done | Proposal §3; thesis chapters in `docs/chapters`, `scripts/generate_literature_review_chapter2.py` |
| **Obj 2** — Study of adversarial NNs / self-distillation | ✅ Done | Design docs (`docs/reports/Critic_Distillation_Flow.md`, `AGD_DOCUMENTATION.md`) |
| **Obj 3** — Design & develop the AGD system | ✅ ~Done | Full pipeline below; live React + FastAPI demo app |
| **Obj 4** — Quantitative + qualitative evaluation vs baselines | ⚠️ **Partial** | Metrics all implemented; but `ablation_results.csv` is **stale** (pre-improved-loop, all `score_delta = 0`) and the promised **Objaverse/GSO** datasets were never used |

### Architecture components (proposal §5.3) vs what exists

| Proposal component | Status | What exists in the repo |
|---|---|---|
| Generative pipeline (SDS synthesis of SDF-mesh from **text/image**) | ⚠️ Adapted | Shap-E (image→3D latent diffusion, `scripts/shape_e_generate.py`) + Tripo3D API. **Not SDS-based and image-only — no text input path.** Deliberate 4 GB-VRAM adaptation; must be documented (see §3) |
| Multi-view renderer | ✅ Done | `src/renderer.py` (RGB/depth/normal/silhouette/edge, Fibonacci sampling) + `src/refinement/diffrender.py` |
| **LMM hallucination detector** (LLaVA-v1.6) | ✅ **Resolved 2026-07-06** | `src/lmm_detector.py` gained a **GGUF/CPU backend** (`LlavaGgufDetector`, llama-cpp-python) — LLaVA-v1.6-Mistral-7B Q4 (~4.4 GB, `llava_gguf_cache/`) runs locally on CPU; `create_detector()` picks the backend by file type; wired through `--use-vlm --llava-model-path *.gguf` in `agd_pipeline.py` / `refinement/cli.py` |
| Adversarial geometric critic (GNN, Laplacian variance, Betti/genus) | ✅ Done | `src/discriminator.py` (topology + spectral), `src/critic.py` + trained GNN (`gnn_critic.pt`, val MSE 9.3e-4, Pearson r≈0.94). Caveat: trained on **heuristic pseudo-labels from 12 meshes**, and "adversarial" is a critic-regressor, not a GAN — frame carefully in the thesis |
| Grounded refinement loop (energy `E = λL + (1−λ)D`) | ✅ Done & validated | `src/refinement/loop.py` + `optimizers.py` adaptive-λ schedule, topology repair, geometry-preservation guard. Measured: chair −28% score, car photo-grounded −31.5% (`Photo_Grounded_Correction_Test_Report.md`) |
| SDS self-distillation teacher | ✅ **Resolved 2026-07-06** | Blockers cleared (CUDA torch 2.12 installed, SD1.5 fully cached, VRAM free): teacher loads in ~20 s / ~2 GB VRAM and ran **end-to-end in the correction loop**. Chair, identical settings: plain loop −28.7% vs **`--sds` −42.5%** (spectral irregularity 17.2 → 1.0). New `--sds` / `--reference-image` flags in `scripts/hallucination_free.py` mirror the live server's composition |

---

## 2. The 3 real gaps (ranked by thesis risk)

1. **Evaluation gap (highest value, fully unblocked).** Objective 4 promises quantitative comparison
   against baselines on Objaverse/GSO. Everything needed is already implemented
   (`src/ablation.py`, `geometry_metrics.py`) — it just needs to be **re-run with the current
   improved loop** and on at least a **small GSO subset**. GSO gives ground-truth meshes, so
   *Chamfer-to-GT before vs after refinement* becomes a true hallucination measure — the
   headline table of the thesis.
2. **LMM detector gap (core to the narrative).** The whole proposal is framed against Hallo3D's
   LMM approach. Having `lmm_detector.py` that has *never produced an output* is the weakest
   point in a viva. Fix: run LLaVA-v1.6 **quantized (GGUF Q4, ~4.4 GB) on CPU** via
   `llama-cpp-python` on a handful of rendered views. Even a small "LMM vs geometric-critic
   agreement" study directly *proves the research gap* (secondary reasoning hallucinations).
3. **SDS teacher never executed.** One successful run on one mesh turns "written but blocked"
   into "demonstrated". If the environment still blocks it, the existing documentation in
   `sds_guidance.py` + test report already makes an honest future-work claim.

---

## 3. Deviations from the proposal — document these, don't hide them

Write one short "Scope adaptations" subsection in the thesis (methodology chapter) covering:

| Proposal said | Project does | Justification |
|---|---|---|
| RTX 3090/4090, 24 GB VRAM | RTX 2050, 4 GB | Hardware availability; drove every design decision below |
| Threestudio + SDS text-to-3D generation | Shap-E / TripoSR / Tripo3D image-to-3D | Threestudio SDS needs ≥12 GB; Shap-E is MIT-licensed and runs in 4 GB. Hallucinations still arise (hidden-side invention) — the detection/correction research question is unchanged |
| Text prompt input | Single-photo input | Photo input gives a *ground-truth reference* (CLIP photo-grounding, −31.5% demonstrated) — a strength, not a loss |
| LLaVA-v1.6 local deployment | Quantized GGUF on CPU (Day 2) | Same model family, feasible memory footprint |
| Objaverse + GSO benchmarking | GSO subset (~10–15 objects) + own photo set | Full Objaverse is multi-TB; a curated GSO subset with GT meshes is a stronger per-object evaluation |
| "Adversarial" critic | Trained GNN critic-regressor (not GAN-trained) | Distillation-with-critic framing; state this precisely in the thesis |

---

## 4. Three-day plan

> All Python via the **project venvs only**: root `.venv` for AGD/eval/server, `TripoSR\.venv-triposr` for generation.

### Day 1 — Evaluation (unblocked, highest thesis value)

**Goal: fresh quantitative results proving the improved loop works, on promised-dataset data.**

1. **Commit the current working tree first** (uncommitted: frontend, server, loop/optimizers/detectors,
   deleted `triposr_generate.py`). You cannot afford to lose this state.
2. **GSO mini-benchmark** (morning):
   - Download 10–15 Google Scanned Objects (each ~10–50 MB, resumable — safe on flaky internet).
   - For each: take/render one photo → Shap-E generate → run `scripts/hallucination_free.py`.
   - Compute **Chamfer/HD95 to the GT mesh** for raw vs corrected output → one CSV + one bar chart.
   - Acceptance: a table showing corrected meshes are closer to GT than raw generations.
3. **Re-run the ablation** (afternoon) on `generated_meshes/` with the *current* loop:
   conditions = {no-correction baseline, heuristic critic, GNN critic, GNN + photo-grounding}.
   Replaces the stale `src/ablation_out/ablation_results.csv` (currently all zeros from the old single-pass code).
4. **Overnight:** start the LLaVA-v1.6 GGUF download (~4.4 GB, e.g. `llava-v1.6-mistral-7b.Q4_K_M.gguf` + mmproj) in the background so Day 2 isn't blocked by the unstable connection.

### Day 2 — LMM detector validation (closes the Hallo3D-narrative gap)

**Goal: `lmm_detector.py` produces real output, and you have data on LMM vs geometric critic.**

1. `pip install llama-cpp-python` into the root `.venv`; add a GGUF/CPU backend path to
   `LLaVADetector` (keep the existing HF path intact).
2. Run `--use-vlm` on rendered views of **3–5 meshes** you already know the ground truth for
   (chair with genus errors, car, one clean mesh).
3. Record per-view: what the LMM flagged vs what `detectors.py`/GNN flagged. Cases where the LMM
   **misses or misreports** a known geometric defect are direct evidence for the proposal's
   "secondary reasoning hallucination" claim — write these up as a short table.
4. Acceptance: a `docs/reports/LMM_vs_Geometric_Detection.md` with the comparison table.
   (Fallback if the download/tooling fails: document the substitution per §3 and move on — do not sink Day 2 into it past mid-afternoon.)

### Day 3 — SDS run, docs, freeze

**Goal: everything demonstrated, documented, committed.**

1. **SDS attempt (timeboxed to the morning):** install the local `torch-2.12.0+cu126` wheel into the
   root `.venv` (it's already downloaded at repo root), free VRAM (close Telegram etc.), retry the
   SD1.5 download, run one SDS-enabled refinement on one mesh. Success = one before/after result;
   failure = keep the existing "blocked by environment" documentation as future work.
2. **Update README + docs:** README still documents the deleted `scripts/triposr_generate.py`
   and the TripoSR-first flow — rewrite §3 around Shap-E/`hallucination_free.py`. Add the
   §3 deviations table to the thesis methodology chapter.
3. **Final results report:** merge Day 1–2 numbers into a single
   `docs/reports/Final_Evaluation.md` (GSO table, ablation chart, LMM study, photo-grounding
   result) — this becomes the thesis results chapter's source of truth.
4. **Regenerate visuals** (`scripts/generate_ch6_visuals.py` etc.), smoke-test the live app once
   end-to-end, delete the 2.4 GB torch wheel from the repo root (or add to `.gitignore`), **commit everything**.

### Explicitly out of scope (do not spend the 3 days on these)

- Text-to-3D input (Shap-E text300M) — nice-to-have; the photo-input deviation is already defensible.
- Retraining the GNN on human-annotated data — acknowledged future work (`EXP_06_Progress.md` §2.3).
- Full Objaverse benchmarking, Threestudio integration, `.tri` loader — future work.

---

## 5. Bottom line

| | |
|---|---|
| **System built?** | Yes — all 5 proposal components exist; 4 validated, LMM detector untested |
| **Biggest risk** | Claiming an evaluation/LMM component the examiner asks to see running |
| **3-day focus** | Day 1 evidence (GSO + ablation) → Day 2 LMM study → Day 3 SDS + docs + freeze |
| **Defense posture** | Every deviation is hardware-driven, deliberate, and documented — that's a methodology strength if stated up front |
