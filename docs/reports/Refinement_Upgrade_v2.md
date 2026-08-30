# AGD Refinement Loop — v2 Upgrade Report

> **Date:** 2026-06-12
> **Scope:** Detection (Stage 4–5), Grounding (Stage 6), and the Refinement Loop (Stage 7) of the AGD pipeline.

This document describes the upgraded hallucination **detection** technologies and the upgraded hallucination **correction** method, plus the rebuilt `src/refinement/` package that ties them together.

---

## 1. Why the Upgrade Was Needed

The v1 system had four structural problems, all confirmed in the project's own reports:

1. **Scores never improved** (`report.md` §4): the optimizer only moved vertex positions, but ~60% of the hallucination score comes from *topology* (components, genus). Smoothing cannot change topology, so the loop could not actually remove hallucinations.
2. **Dense views were wasted**: with `--num-views 36`, views are named `view_000…`, but the consistency checker only compared 3 fixed canonical pairs and the grounding module only knew 6 canonical directions. All dense-view detection signal was silently discarded.
3. **`ablation.py` was broken**: it imported `remove_small_components`, `use_cotangent`, `depth_paths=`, `_extract_depth_paths` — features described in `EXP_06_Progress.md` that did not exist in the code (lost during a restructure).
4. **Renderer culling bug**: back-face culling rejected faces *facing* the camera (`fn_cam[2] >= 0`) while the z-buffer kept the faces *nearest* the camera — two inconsistent conventions that degraded every rendered buffer (RGB, depth, normals) used for detection. Fixed in `renderer.py`.

---

## 2. Detection Upgrades (how hallucinations are found)

Detection is now a set of **pluggable detectors** (`src/refinement/detectors.py`), each emitting per-view severities in [0, 1], max-fused into one severity map. Every detector can be toggled or re-weighted independently — ablations become one-line config changes.

### 2.1 Angular all-pairs view consistency (`ConsistencyDetector`)
- Every view is compared against its **angular neighbours** on the view sphere, weighted by `exp(-(angle/σ)²)`. Dense Fibonacci scans now contribute real signal.
- The kernel width auto-widens to the nearest-neighbour view spacing, so sparse schedules (6–8 views) still produce comparisons.
- **Embeddings use depth maps**, not RGB: the renderer colours faces pseudo-randomly, so RGB similarity is noise; depth is shading-invariant and captures exactly the *shape* consistency we care about.
- Severity is **median-relative**: nearby views of any object differ somewhat (the object rotates). A hallucinated region is a view that disagrees with its neighbours *more than is typical for this object*. This self-calibration removed the saturation observed in testing (all views = 1.0 regardless of quality).

### 2.2 Janus detection (`JanusDetector`) — new
- Near-opposite view pairs (camera angle ≥ 150°) are compared after **horizontally mirroring** one depth image.
- A healthy object looks different from front and back; the Janus artifact duplicates the front on the back, so mirrored opposite-view similarity becomes anomalously **high**. Severity ramps above a similarity threshold (default 0.90).

### 2.3 Depth-tear + silhouette fragmentation (`DepthAnomalyDetector`) — new
- **Depth-tear density**: fraction of interior object pixels with depth gradient above 0.20. Median-relative across views — empirical calibration showed self-occlusion (bunny's ears over its body) produces *higher* raw density than fragmented meshes, so only outlier views are flagged.
- **Silhouette fragmentation**: connected-component count of the per-view silhouette mask (`scipy.ndimage.label`). One solid object ⇒ one island per view; every extra island is direct 2D evidence of floating geometry. This signal cleanly separated Mr_Bean (mean 0.48) from bunny (0.00) in calibration.

### 2.4 VLM detection (`VLMDetector`)
- Wraps the existing LLaVA detector; now **subsamples views** (default 6, evenly spaced) so dense scans don't multiply inference cost.

### 2.5 Geometric critic upgrade (`critic.py`)
The heuristic critic now combines **four** per-vertex features (was two):

| Feature | Weight | Catches |
|---|---|---|
| Degree z-score | 0.15 | irregular connectivity |
| Edge-length z-score | 0.15 | stretched/collapsed neighbourhoods |
| **Curvature anomaly** (normal vs mean 1-ring normal) | 0.35 | spikes, folds, interpenetrating sheets |
| **Floater score** (component size, scipy csgraph) | 0.35 | floating-blob fragments |

Weights are configurable via `CriticConfig`. The GNN critic also gained the missing `state_dict`/`load_state_dict` plumbing, so `gnn_train.py` checkpoints actually save and load.

---

## 3. Grounding Upgrade (2D detections → 3D constraints)

`grounding.py` adds **projection-based grounding** (`project_view_scores_to_vertices`):

- Vertices are projected with the *same camera model the renderer uses* (recovered per view from `renderer.view_angle_map` / `infer_view_angles`).
- A vertex receives a view's severity only if it (a) **faces** that camera and (b) survives a coarse **z-buffer occlusion test** (96² grid, nearest-vertex-per-cell).
- Severities are max-accumulated across views and smoothed one ring to avoid speckle.

This replaces the "extreme extent along 6 canonical directions" heuristic, which is kept as `map_views_to_vertex_bias` for ablation comparison (and now also understands dense view names). `_expand_mask` was rewritten with sparse matrix products (one mat-vec per hop instead of nested Python loops).

---

## 4. Correction Upgrades (how hallucinations are removed)

### 4.1 Topology repair stage (`src/refinement/repair.py`) — the key fix
Smoothing cannot change topology, so the loop now has an explicit **structural repair stage** (first iteration, optionally every N iterations):

1. **Merge duplicate vertices** *first* — many exports are polygon soup; component analysis is only meaningful on merged connectivity (verified on `mba1.obj`: 13,368 raw face-components vs ~5,000 after merge).
2. **Floater removal** (`optimizer.remove_small_components`) — components below a face-fraction threshold are deleted; the largest component is always kept.
3. **Degenerate / duplicate face removal.**
4. **Hole filling** (`trimesh.repair.fill_holes`).

Every action is recorded in a `RepairReport` (before/after vertices, faces, components).

### 4.2 Optimizer upgrades (`optimizer.py`, `src/refinement/optimizers.py`)
- **Cotangent-weighted Laplacian** (`use_cotangent=True`) — angle/area-aware smoothing (clamped-cotan scheme), much gentler on shape detail than the uniform Laplacian.
- **Learning-rate decay across outer iterations** (`lr_decay`) — aggressive early correction, fine-tuning later, with an early-exit tolerance.
- **Hard displacement clamping** (`clamp_fraction`) — per-step movement limited to a fraction of the bounding-box diagonal; prevents vertex explosions.
- **Persistent anchor** across outer iterations (re-initialised automatically when repair changes the vertex count).
- **`TaubinOptimizer`** — λ|μ smoothing that removes high-frequency noise *without volume shrinkage*.
- **`CompositeOptimizer`** — chain optimizers per iteration.
- Sparse operators are built **once per call** instead of every iteration.

All of this restored the exact API `ablation.py` expects (`use_cotangent`, `lr_decay`, `lr_tol`, `clamp_fraction`, `remove_small_components`) — the ablation runner imports and runs again.

### 4.3 Loop upgrades (`src/refinement/loop.py`)
The loop is now six explicit stages per iteration:

```
repair (topology) → render → detect (fused) → ground (projection) → refine → evaluate
```

- **Per-iteration metrics** (`compute_loop_metrics`): components, genus, spectral irregularity (CV of inverse-edge-length weighted degree — *position-sensitive*, unlike the combinatorial spectrum), and a vectorised face-quality penalty. Combined with mean view severity into one convergence score.
- **Early stopping** with patience; **best-iterate tracking** (the returned mesh is the best-scoring one, not just the last).
- **`loop_history.json`** written per run: config snapshot, repair report, and every iteration's metrics — ready for thesis plots.

---

## 5. Verification Results

| Test | Result |
|---|---|
| `Mr_Bean.obj` (heavily hallucinated) | loop score **0.942 → 0.536**; components **664 → 10**; floaters removed (2,620 → 1,117 faces); early stop at iter 2 |
| `bunny.ply` (clean control) | loop score 0.074 (vs Mr_Bean's 0.94 — strong discrimination); **no spurious repair**; consistency/janus/fragmentation all ≈ 0 |
| `mba1.obj` (worst case, score 1.0 in v1) | components **11,141 → 8**; loop score **0.913 → 0.785**; dominant geometry preserved after merge-then-remove fix |
| `agd_pipeline.py` end-to-end | floater removal + full metric suite (CD/HD95/NCS/SSIM/IoU) working |
| `ablation.py` | imports restored, all referenced APIs exist again |

Calibration evidence (per-view severities, depth embeddings):

| Signal | bunny (clean) | Mr_Bean (hallucinated) |
|---|---|---|
| consistency | 0.00 | mean 0.38 |
| janus | 0.00 | 0.00 (correct — not a Janus case) |
| fragmentation | 0.00 | mean 0.48 |

---

## 6. How to Run

```powershell
# Iterative loop with everything enabled (dense views, cotangent smoothing)
python src/refinement/cli.py --input-file 3d_samples/mba1.obj `
    --output-dir agd_outputs/loop_mba1 --render-views --num-views 24 `
    --outer-iters 6 --use-cotangent

# Ablation-style switches
#   --no-repair / --no-janus / --no-depth-anomaly / --no-projection-grounding
#   --optimizer taubin
#   --detector weights via the Python API (RefinementLoopConfig.detector_weights)

# Legacy single-pass pipeline (now with floater removal)
python src/agd_pipeline.py --input-dir 3d_samples --output-dir agd_outputs `
    --render-views --remove-floaters
```

Per-run metrics land in `<output-dir>/loop_history.json`.

---

## 7. Remaining Research Work (unchanged from project plan)

1. SDS / text-to-3D integration (`threestudio`).
2. GNN critic training on real (non-pseudo) labels — the four heuristic features above are also better GNN input features than the original two.
3. Large-scale VLM evaluation (`--use-vlm`) against the geometric detectors.
4. Benchmark evaluation on Objaverse / GSO.
