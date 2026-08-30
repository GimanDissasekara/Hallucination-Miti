# EXP_06 — AGD Hallucination Mitigation Pipeline

This repository is a research workspace for mitigating hallucinations in single-view 3D reconstruction.
The codebase takes an image, produces a 3D mesh, analyzes the mesh for structural and geometric hallucinations,
applies correction loops, and writes reports and dashboard state for inspection.

At a high level the repository contains:

- a mesh-generation path using the local image-to-3D generators in `scripts/`
- a batch AGD pipeline in `src/agd_pipeline.py`
- an iterative refinement loop in `src/refinement/`
- a live FastAPI backend in `server/app.py`
- a React dashboard in `frontend/`
- research artifacts, reports, and generated outputs in the various data folders

## Repository Layout

The main folders and their roles are:

- `src/` — core Python pipeline code: metrics, detectors, grounding, optimization, refinement, and report generation.
- `server/` — FastAPI backend that accepts uploads, runs generation and correction, and streams live progress.
- `frontend/` — Vite + React dashboard that visualizes pipeline stages, live logs, mesh previews, and metrics.
- `scripts/` — user-facing runners and batch utilities.
- `TripoSR/` — vendored generator project and its dedicated virtual environment.
- `triposr_inputs/` — input images to process.
- `generated_meshes/` — generated `.obj` meshes before correction.
- `agd_outputs/` — AGD outputs, refined meshes, and reports.
- `Hallucination free output/` — output from the improved iterative correction flow.
- `3d_samples/` — reference or calibration meshes used in experiments.
- `docs/` — research notes, integration progress, and generated documentation.
- `tests/` — smoke tests and notebook experiments.

## End-to-End Flow

```mermaid
flowchart LR
    A[Input image in triposr_inputs/] --> B[Generator script]
    B --> C[generated_meshes/*.obj]
    C --> D[AGD pipeline / refinement loop]
    D --> E[corrected mesh]
    D --> F[Markdown report]
    D --> G[React dashboard / live events]
```

The workflow is intentionally split into two stages:

1. Mesh generation from a single image.
2. Hallucination detection plus correction.

The generated mesh is the object of study. The correction code measures things like disconnected components, genus, spectral irregularity, silhouette inconsistency, and surface roughness, then tries to reduce those errors with a refinement loop.

## Setup

The repository is designed to stay self-contained inside the `EXP_06` workspace. It uses two Python environments:

- `.venv` at the repo root for AGD, the backend server, and support scripts.
- `TripoSR\.venv-triposr` for image-to-3D generation.

Install the root environment with:

```powershell
py -3.10 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Install the generator environment with:

```powershell
py -3.10 -m venv TripoSR\.venv-triposr
TripoSR\.venv-triposr\Scripts\pip install -r TripoSR\requirements.txt
TripoSR\.venv-triposr\Scripts\pip install "numpy<2" scikit-image moderngl onnxruntime
```

If you use the Shap-E generator, install it into the generator environment:

```powershell
TripoSR\.venv-triposr\Scripts\pip install git+https://github.com/openai/shap-e.git ipywidgets
```

The root `.env` file controls the default paths:

```ini
IMAGE_INPUT_DIR=triposr_inputs
MESH_DIR=generated_meshes
AGD_OUTPUT_DIR=agd_outputs/triposr
```

Relative paths are resolved from the repo root. Any command-line path argument overrides `.env`.

## What Each Major File Does

### Core pipeline

- `src/agd_pipeline.py` — batch AGD pipeline. Loads meshes, renders views, computes metrics, detects hallucination patterns, refines the mesh, and writes Markdown reports.
- `src/refinement/cli.py` — command-line interface for the iterative repair→render→detect→ground→refine loop.
- `src/refinement/loop.py` — implementation of the iterative correction loop.
- `src/refinement/optimizers.py` — optimizer implementations such as anchored Laplacian smoothing, Taubin-style smoothing, and adaptive schedules.
- `src/refinement/repair.py` — topology repair logic: hole filling, component removal, and mesh cleanup.
- `src/refinement/detectors.py` — loop-stage detectors used during iterative correction.
- `src/refinement/diffrender.py` — differentiable rendering support used by the loop.

### Analysis and metrics

- `src/critic.py` — builds the critic used to score meshes.
- `src/discriminator.py` — topology and spectral analysis; produces hallucination-related scores.
- `src/geometry_metrics.py` — geometry error metrics such as distance, normal, curvature, and view-aggregate scores.
- `src/grounding.py` — maps render detections back to likely mesh regions.
- `src/renderer.py` — multi-view rendering utilities.
- `src/view_consistency.py` — compares views for inconsistencies and Janus-like artifacts.
- `src/lmm_detector.py` — optional vision-language detector integration.
- `src/clip_guidance.py` — CLIP-based guidance hooks.
- `src/sds_guidance.py` — SDS diffusion prior guidance.

### Research support

- `src/gnn_train.py` — trains the GNN critic checkpoint saved as `gnn_critic.pt`.
- `src/ablation.py` — ablation and evaluation runner for the research pipeline.
- `src/optimizer.py` — legacy or shared optimization helpers used by the broader pipeline.

### Live backend and dashboard

- `server/app.py` — FastAPI app that accepts image uploads, chooses a generator, runs the correction loop, and streams progress with Server-Sent Events.
- `frontend/src/App.jsx` — root dashboard state machine. It receives live events, updates stage status, displays logs, and loads historical results.
- `frontend/src/components/UploadPanel.jsx` — upload and options UI.
- `frontend/src/components/PipelineFlow.jsx` — visual stage tracker.
- `frontend/src/components/LiveProgress.jsx` — live run status and logs.
- `frontend/src/components/MeshViewer.jsx` — mesh preview component.
- `frontend/src/components/MetricsPanel.jsx` — displays before/after metrics and repair results.
- `frontend/src/components/HistoryChart.jsx` — history visualization of prior runs.

### User-facing scripts

- `scripts/run_triposr_agd.ps1` — one-command batch runner: generator step plus AGD step.
- `scripts/hallucination_free.py` — improved iterative correction orchestrator that writes the dedicated `Hallucination free output/` folder.
- `scripts/shape_e_generate.py` — Shap-E image-to-mesh generator.
- `scripts/create_report.py`, `scripts/generate_report.py`, `scripts/generate_visuals.py`, and related helpers — research/report automation.

## Adjustable Parameters

### Path and environment settings

These are controlled through `.env` and `src/config_env.py`:

- `IMAGE_INPUT_DIR` — default folder of input images.
- `MESH_DIR` — folder where generated meshes are stored and later re-read.
- `AGD_OUTPUT_DIR` — folder where AGD outputs refined meshes and reports.
- `SHAP_E_CACHE` — optional override for the Shap-E weight cache.

### Batch AGD pipeline: `src/agd_pipeline.py`

Important flags:

- `--input-dir` — mesh directory to process.
- `--input-file` — single mesh to process.
- `--output-dir` — where refined meshes and reports are written.
- `--iterations` — number of optimization steps.
- `--lr` — optimization step size.
- `--lambda-geo` and `--lambda-distill` — balance geometry and distillation terms.
- `--top-fraction` and `--expand-hops` — select and expand influential vertices.
- `--use-gnn` and `--gnn-checkpoint` — enable the GNN critic.
- `--render-views` — produce multiview renders.
- `--view-size` and `--num-views` — rendering resolution and camera count.
- `--view-method` and `--fov-deg` — camera sampling geometry.
- `--edge-threshold` — edge detection sensitivity.
- `--use-vlm`, `--llava-model-path`, `--llava-model-base`, `--llava-mmproj-path`, `--llava-max-new-tokens` — optional LLaVA-based detection.
- `--consistency-threshold`, `--view-extent`, `--normal-threshold`, `--n-sample-pts` — detection and grounding thresholds.
- `--skip-geometry-metrics` — skip the expensive geometry metrics pass.
- `--remove-floaters` and `--min-face-fraction` — remove tiny disconnected components.
- `--report-dir` and `--no-report` — control report generation.

### Iterative loop: `src/refinement/cli.py`

Important flags:

- `--input-file` — required mesh input.
- `--output-dir` — output directory for the loop run.
- `--outer-iters` — number of repair→render→detect→refine rounds.
- `--no-early-stop`, `--score-tol`, `--patience`, `--no-keep-best` — convergence behavior.
- `--render-views`, `--view-size`, `--num-views`, `--view-method`, `--fov-deg`, `--edge-threshold` — rendering controls.
- `--consistency-threshold`, `--sigma-deg`, `--no-janus`, `--janus-threshold`, `--no-depth-anomaly` — detection controls.
- `--no-projection-grounding`, `--projection-grid`, `--view-extent`, `--normal-threshold`, `--top-fraction`, `--expand-hops` — grounding controls.
- `--no-repair`, `--repair-every`, `--min-face-fraction`, `--no-fill-holes` — repair controls.
- `--optimizer`, `--inner-steps`, `--lr`, `--lr-decay`, `--lambda-geo`, `--lambda-distill`, `--use-cotangent`, `--clamp-fraction` — optimizer controls.
- `--adaptive-schedule`, `--lambda-geo-end`, `--lambda-distill-end` — adaptive schedule controls.
- `--use-gnn`, `--gnn-checkpoint`, `--use-vlm`, `--llava-*` — optional critic and VLM controls.

### Improved correction orchestrator: `scripts/hallucination_free.py`

Important flags:

- `--input-dir` — directory of meshes to correct.
- `--input-file` — one mesh to correct.
- `--output-dir` — output folder, defaulting to `Hallucination free output/`.
- `--frontend-public` — copy outputs into a React public folder if you want to serve them directly.
- `--outer-iters` — number of loop rounds.
- `--repair-every` — topology repair interval.
- `--min-face-fraction`, `--patience`, `--no-early-stop` — loop stopping and cleanup behavior.
- `--num-views`, `--view-size`, `--no-render` — rendering and detection tradeoffs.
- `--inner-steps`, `--lr`, `--lr-decay`, `--lambda-geo`, `--lambda-distill`, `--lambda-geo-end`, `--lambda-distill-end`, `--clamp-fraction` — optimizer tuning.
- `--sds` — enable the diffusion prior guidance if the environment supports it.
- `--reference-image` — use a source photo for photo-grounded detection and CLIP correction.
- `--use-vlm`, `--llava-model-path`, `--llava-mmproj-path`, `--llava-max-new-tokens`, `--vlm-max-views` — add the local LLaVA (LMM) hallucination detector to the loop's detection stage. Fused with the geometric detectors; forces neutral-grey renders so the model sees shape. Slow on CPU (~1–2 min/view), off by default.

### Live backend: `server/app.py`

The backend accepts these form fields when creating a job:

- `image` — uploaded image file.
- `generator` — `shape-e` or `tripo3d`.
- `num_views` — number of views for the correction loop.
- `outer_iters` — correction loop rounds.
- `render` — whether to render multiview frames.

## Running the Pipeline

### Batch mode

Run the improved batch correction flow:

```powershell
.venv\Scripts\python.exe scripts\hallucination_free.py --num-views 12 --outer-iters 6
```

Run a single mesh instead of the whole folder:

```powershell
.venv\Scripts\python.exe scripts\hallucination_free.py --input-file generated_meshes\chair_shape.obj --no-render
```

### Batch AGD pipeline

The AGD batch pipeline processes the meshes in `MESH_DIR` and writes corrected outputs and Markdown reports:

```powershell
.venv\Scripts\python.exe src\agd_pipeline.py --render-views --remove-floaters --num-views 36 --iterations 10
```

### Live dashboard

Start the backend:

```powershell
.venv\Scripts\python.exe server\app.py
```

Start the frontend in the `frontend/` folder:

```powershell
npm install
npm run dev
```

The dashboard sends uploads to the FastAPI backend, listens for SSE progress events, and shows the generated and corrected meshes side by side.

### Generator script

The repository currently includes the Shap-E generator script:

```powershell
TripoSR\.venv-triposr\Scripts\python.exe scripts\shape_e_generate.py --images triposr_inputs --output generated_meshes
```

The batch PowerShell runner, `scripts/run_triposr_agd.ps1`, is still present as the all-in-one orchestration entry point and forwards its path defaults from `.env`.

## Outputs

The main output locations are:

- `generated_meshes/` — raw meshes produced from input images, plus one folder
  per web-app run (the run library, below).
- `agd_outputs/triposr/` — AGD-refined meshes and per-model Markdown reports.
- `Hallucination free output/meshes/` — corrected meshes from the batch CLI.
- `Hallucination free output/reports/` — before/after reports and summaries.
- `Hallucination free output/manifest.json` — manifest written by the batch CLI.

Typical file flow:

```text
triposr_inputs/myobject.jpg
  -> generated_meshes/myobject_shape.obj
  -> agd_outputs/triposr/myobject_shape_agd.obj
  -> agd_outputs/triposr/reports/myobject_shape_report.md
```

### Run library (web app)

Every run finished in the web app is archived automatically under
`generated_meshes/`, one folder per run, holding **both** meshes — before and
after correction — so a result can be reopened long after the job dir is gone:

```text
generated_meshes/20260803-142530_sofa_a1b2c3d4/
  generated.obj            # hallucinated, straight from the generator
  hallucination_free.obj   # corrected
  input.jpg                # the photo the run started from
  run.json                 # scores, metrics, repair report, per-iteration history
```

The dashboard lists these under **Saved runs** (`GET /api/library`), and opening
one reloads its meshes and metrics into the viewers. Results produced before the
library existed — the batch-CLI manifest and the loose meshes in these folders —
are listed alongside as read-only *Archive* entries; nothing was moved or
rewritten to introduce the new layout. Run folders are git-ignored; the batch CLI
is unaffected, since it globs `generated_meshes/` non-recursively.

## Notes On The Research Code

The repo is built around the idea that many failures in single-image 3D generation are topological rather than just surface-noise problems. That is why the pipeline includes both geometric optimization and topology repair.

The live dashboard is useful for inspecting these differences in real time:

- the generator stage creates the initial mesh
- the render stage produces multiview observations
- the detector stage flags hallucination-like behavior
- the correction loop applies repair and refinement
- the save stage writes the final result and metrics

Some runs may improve surface smoothness without changing the core hallucination score much. In that case the code usually indicates that the mesh still has disconnected components or holes that smoothing alone cannot fix.

## Practical Starting Points

1. Drop a single object image into `triposr_inputs/`.
2. Run `scripts/hallucination_free.py` or the live backend.
3. Inspect the generated Markdown report in the relevant `reports/` folder.
4. Compare the original and corrected meshes in the dashboard.
5. Tune `--num-views`, `--outer-iters`, `--repair-every`, `--lr`, and the lambda weights if the mesh is over-smoothed or under-corrected.

## Known Limitations

- Some generators are GPU-sensitive and may fall back to CPU if CUDA is unavailable.
- Topological defects can be harder to fix than simple surface noise.
- The live app expects a running backend and a compatible front-end setup.
- Report quality depends on the mesh format and the quality of the input image.
