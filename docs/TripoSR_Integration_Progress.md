# TripoSR Integration — Research Progress

## Research Goal

Mitigate hallucinations in AI-generated 3D meshes using the AGD (Adversarial Geometry Distillation) pipeline.
TripoSR is used as the **hallucination source** — it generates geometrically flawed 3D meshes from single images,
which are then fed into the AGD pipeline for detection and mitigation.

---

## What Has Been Done

### 1. Environment Setup
- Created isolated Python 3.10 virtual environment at `TripoSR/.venv-triposr/`
- Reason: TripoSR conflicts with EXP_04's LLaVA dependencies (transformers, einops versions)
- AGD pipeline continues to use `../EXP_04/.venv` (unchanged)

### 2. Dependency Fixes Applied

| Problem | Fix |
|---------|-----|
| `torchmcubes` — no Windows/Python 3.10 wheel | Replaced with `scikit-image.measure.marching_cubes` |
| `numpy 2.x` incompatible with torch 2.1.0 | Downgraded to `numpy 1.26.4` |
| `moderngl` missing | Installed separately |
| `onnxruntime` missing (needed by rembg) | Installed separately |
| Negative numpy strides → tensor error | Added `.copy()` on verts/faces arrays |

**Patched file:** `TripoSR/tsr/models/isosurface.py`
- Replaced `from torchmcubes import marching_cubes` with a scikit-image wrapper

### 3. Model Weights
- Model: `stabilityai/TripoSR` (~1.6 GB)
- Cached at: `C:\Users\ASUS\.cache\huggingface\hub\models--stabilityai--TripoSR\`
- Download was unstable over network; resolved with auto-resume script + browser download

### 4. Integration Scripts Created

| File | Purpose |
|------|---------|
| `scripts/triposr_generate.py` | Batch-generates hallucinated meshes from images using TripoSR |
| `scripts/run_triposr_agd.ps1` | End-to-end runner: TripoSR → AGD pipeline in one command |
| `TripoSR/download_model.py` | Robust model downloader with auto-resume on timeout |

### 5. Folder Structure
```
EXP_06/
├── TripoSR/                    ← cloned repo + .venv-triposr
├── triposr_inputs/             ← put your input images here
├── 3d_samples/
│   └── triposr/                ← TripoSR-generated meshes land here
├── agd_outputs/
│   └── triposr/                ← AGD-refined meshes saved here
└── scripts/
    ├── triposr_generate.py
    └── run_triposr_agd.ps1
```

---

## Current Status

- [x] TripoSR installed and patched
- [x] Model weights downloaded (1.6 GB)
- [x] Integration scripts written
- [x] First successful mesh generation (`chair.png` → `output/0/mesh.obj`, 6 MB)
- [x] **End-to-end pipeline test complete** (TripoSR → AGD → refined mesh)

---

## First Run Results — `chair_triposr.obj`

### TripoSR Hallucinations Detected (BEFORE AGD)

| Metric | Value | Interpretation |
|--------|-------|----------------|
| Hallucination score | **0.630** | Moderate-high hallucination |
| Spectral variance | **0.41420** | High geometric noise |
| Fiedler value | **≈0.000** | Poor mesh connectivity |
| Components | **2** (15 before floater removal) | Multi-body hallucinations |
| Genus | **8.0** | 8 topological holes |
| Euler characteristic | **-14.0** | Highly non-manifold |
| Angular normal error | **18.34° mean / 72.41° p95** | Surface orientation errors |
| Hausdorff distance | **0.031** | Geometric deviation |
| Normal consistency | **0.874** | Some surface normal flipping |
| Edge IoU (worst view) | **0.368** | Silhouette inconsistency |

### After AGD (10 iterations, lr=0.15)

| Metric | Before | After | Change |
|--------|--------|-------|--------|
| Score | 0.630 | 0.630 | → 0 |
| Variance | 0.41420 | 0.41420 | → 0 |
| SSIM | — | 0.9481 | — |
| Curvature | 0.002098 | 0.001186 | ↓ 43% |

### Research Observation
The score did not improve after 10 iterations. This is a **significant finding**:
- TripoSR's hallucinations are primarily **topological** (genus=8, multi-component) rather than vertex-level noise
- The AGD vertex optimizer is effective at surface smoothing (curvature ↓43%) but cannot resolve topological errors
- **Next step**: Investigate topology-aware repair or pre-processing before AGD optimization

---

## How to Run (Once Testing Passes)

### Option A — Full pipeline (one command)
```powershell
cd "C:\Users\ASUS\OneDrive - University of Moratuwa\Desktop\Research in Gen AI\EXP_06"

# Place images in triposr_inputs/, then:
.\scripts\run_triposr_agd.ps1 -NumViews 36 -Iterations 10
```

### Option B — Step by step
```powershell
# Step 1: Generate hallucinated meshes with TripoSR
cd TripoSR
.\.venv-triposr\Scripts\python.exe ..\scripts\triposr_generate.py --images ..\triposr_inputs --output ..\3d_samples\triposr

# Step 2: Run AGD hallucination mitigation
cd ..\src
..\..\..\EXP_04\.venv\Scripts\python.exe agd_pipeline.py `
    --input-dir ..\3d_samples\triposr `
    --output-dir ..\agd_outputs\triposr `
    --render-views --remove-floaters --num-views 36
```

### Option C — TripoSR examples (no images needed)
```powershell
cd TripoSR
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
.\.venv-triposr\Scripts\python.exe run.py examples/chair.png --output-dir output/ --no-remove-bg
```

---

## What Hallucinations TripoSR Produces

TripoSR generates from a **single image** and must invent geometry it cannot see.
This creates predictable, research-relevant hallucination types:

| Hallucination | Description | AGD Metric That Catches It |
|---|---|---|
| **Floaters** | Disconnected geometry blobs | `topology.components > 1` |
| **Phantom geometry** | Invented hidden-side surfaces | High `hallucination_score`, `eigen_variance` |
| **Spikes / needles** | Thin erroneous protrusions | High `roughness_rms`, `hausdorff_95pct` |
| **Concavity errors** | Wrong depth on occluded parts | High `angular_mean_deg`, low `normal_consistency` |
| **Janus problem** | Multi-face / mirror artifacts | Low `mean_ssim` across views |

---

## What To Do Next

1. **Confirm test generation works** — `chair.png` → `output/0/mesh.obj`
2. **Run end-to-end pipeline test** — feed generated mesh into `agd_pipeline.py`
3. **Batch generation** — run on all 14 TripoSR example images to build a hallucination dataset
4. **Quantify hallucination baseline** — record `hallucination_score`, `eigen_variance`, `roughness_rms` before AGD
5. **Evaluate mitigation** — compare before/after scores across the batch
6. **Add your own input images** — drop `.png`/`.jpg` files into `triposr_inputs/` for domain-specific hallucinations

---

## Known Limitations

- **CPU-only inference**: ~40s per mesh (GPU would be ~3s). Acceptable for research batch generation.
- **Single-image input**: TripoSR always hallucinates occluded surfaces — this is intentional for this research.
- **Background removal**: Disabled (`--no-remove-bg`) for speed. Enable for cleaner inputs with complex backgrounds.
