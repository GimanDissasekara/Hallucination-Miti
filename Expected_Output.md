# Expected Output — Inserting a Hallucinated 3D Model into AGD

> Companion to **`Hallucination happens.md`**. That file explains the *idea*;
> this file shows **what actually comes out** when you drop a hallucinated mesh
> into the pipeline — the artifacts, the concrete before/after numbers, *how*
> the hallucination is corrected, and *how the research makes it better*.

---

## TL;DR

When you insert a hallucinated 3D model, AGD does two structurally different
things and writes a report proving what changed:

1. **Structural repair (topology)** — deletes floaters, merges polygon-soup
   vertices, drops degenerate/duplicate faces, fills small holes. This is the
   *only* thing that moves the **topological** half of the score
   (components + genus).
2. **Grounded vertex refinement (geometry)** — a critic finds *where* the mesh
   looks hallucinated, grounding turns that into a per-vertex gate `w`, and a
   distillation energy nudges only those vertices to smooth spikes/noise while
   an anchor pull preserves the true shape.

**The catch:** the single-pass TripoSR flow ([agd_pipeline.py](src/agd_pipeline.py))
runs only floater-removal + step 2, so on the TripoSR chair the score is stuck
at **0.630 → 0.630** (≈50% of it is topological). The iterative loop
([cli.py](src/refinement/cli.py)) runs the *full* repair stage and the score
**moves**: Mr_Bean **0.942 → 0.536**, mba1 **0.913 → 0.61**. Running the loop is
the first, already-built improvement; the research levers in §5 take it further.

---

## 0. What you insert → what you get back

| You drop in | Stage | You get back |
|---|---|---|
| `triposr_inputs/myobject.jpg` | TripoSR | `generated_meshes/myobject_triposr.obj` (the *hallucination source*) |
| that `.obj` | AGD | `agd_outputs/triposr/myobject_triposr_agd.obj` (the *refined* mesh) |
| — | AGD report writer | `agd_outputs/triposr/reports/myobject_triposr_report.md` + `_SUMMARY.md` |
| — | iterative loop only | `<output-dir>/loop_history.json` (per-iteration metrics, repair report) |

The file name is carried through every stage, so one photo produces one mesh,
one refined mesh, and one report with matching names.

---

## 1. The flow (insert → output)

```
  hallucinated mesh
        │
        ▼
  ┌─────────────────────────── outer iteration ───────────────────────────┐
  │  [1] REPAIR ─► [2] RENDER ─► [3] DETECT ─► [4] GROUND ─► [5] REFINE ─► [6] EVAL ─┘
  │  topology      36 views      per-view       per-vertex     move           score +
  │  (structural)  RGB/depth/sil  severity        weights w      vertices       early-stop
  │  repair.py     renderer.py   detectors.py    grounding.py   optimizer.py   loop.py
  └────────────────────────────────────────────────────────────────────────┘
        │  (single-pass = same minus stages 1–3, run once)
        ▼
  refined mesh  +  Markdown report  (+ loop_history.json for the loop)
```

| # | Stage | File | Changes |
|---|---|---|---|
| 1 | Repair (topology) | [repair.py](src/refinement/repair.py) `repair_topology()` | **topology** — merge verts, drop floaters, fill holes |
| 2 | Render | [renderer.py](src/renderer.py) `render_views()` | nothing — produces images |
| 3 | Detect | [detectors.py](src/refinement/detectors.py) `fuse_detections()` | nothing — per-view severities |
| 4 | Ground | [grounding.py](src/grounding.py) + [critic.py](src/critic.py) | nothing — per-vertex weights `w` |
| 5 | Refine | [optimizer.py](src/optimizer.py) `refine_mesh()` | **vertex positions** |
| 6 | Evaluate | [loop.py](src/refinement/loop.py) `compute_loop_metrics()` | nothing — score + convergence |

---

## 2. How the hallucination is corrected

Hallucinations split into **two kinds**, and one kind can never be fixed by
moving vertices — so there are two mechanisms.

### Mechanism 1 — Structural repair (topology)
*Fixes: floaters, disconnected blobs, holes, degenerate/duplicate faces,
non-manifold surfaces.* These are **connectivity** defects, not position
defects — no amount of vertex moving changes how many separate pieces a mesh
has. Corrected in [repair.py](src/refinement/repair.py) `repair_topology()`:

1. **`merge_vertices()` first** — exported/TripoSR meshes are often "polygon
   soup" (every face owns private vertices); component analysis is only
   meaningful after merging. *(mba1: 11,141 → 1 component once merged.)*
2. **`remove_small_components()`** ([optimizer.py:102](src/optimizer.py#L102)) —
   drops floating fragments outright; the largest body is always kept.
3. **remove degenerate / duplicate faces.**
4. **`fill_holes()`** on small boundary loops.

This is the **only** thing that reduces the component/genus part of the score.

### Mechanism 2 — Grounded vertex refinement (the heart of it)
*Fixes: spikes, surface noise, phantom bumps, jagged geometry — the
positional errors.* A 3-step chain:

**(a) Critic — *where* ([critic.py](src/critic.py)).** A per-vertex anomaly map
in `[0,1]` from **4 features** (high = "looks hallucinated"):

| Feature | Weight | Catches |
|---|---|---|
| Degree z-score | 0.15 | irregular connectivity |
| Edge-length z-score | 0.15 | stretched / collapsed neighbourhoods |
| **Curvature anomaly** (`1 − cos(nᵢ, mean nbr normal)`) | 0.35 | spikes, folds, interpenetrating sheets |
| **Floater score** (component size, scipy csgraph) | 0.35 | floating-blob fragments |

**(b) Grounding — *gate* ([grounding.py](src/grounding.py)).** Keep the top
~10% scoring vertices, expand to whole regions (`expand_hops`), scale to
`[min_weight, max_weight]`, and **fuse the multi-view detector signal** (via
projection onto visible vertices) → per-vertex weights `w`.

**(c) Distillation energy — *move* ([optimizer.py:154](src/optimizer.py#L154) `refine_mesh`).**
Each vertex is nudged by:

```
v ← v − lr · ( λ_geo · Lap(v)  +  λ_distill · (v − anchor) ) · w
```

| Term | Role |
|---|---|
| `λ_geo · Lap(v)` | **denoise** — pull toward neighbours' centroid → flattens spikes/noise |
| `λ_distill · (v − anchor)` | **fidelity** — pull back toward the original/repaired shape → don't lose the real object |
| `· w` | **gate** — only flagged regions move; clean geometry is frozen |

So mitigation = a **tug-of-war** between "smooth away the hallucination" and
"don't lose the true shape," applied only where the critic says. Guards
(displacement clamping `clamp_fraction`, learning-rate decay `lr_decay`) keep it
from exploding.

### The loop closes the feedback
In the iterative path ([loop.py](src/refinement/loop.py)), after refining it
**re-renders, re-detects, re-scores**, then uses **early-stopping + keep-best**
so it returns the best iterate rather than over-smoothing.

### Which mechanism fixes which hallucination

| Hallucination | Mitigated by | Mechanism |
|---|---|---|
| Floaters / multi-body | `remove_small_components()` | structural (M1) |
| Holes / tunnels | `fill_holes()` | structural (M1) |
| Spikes / noise | `λ_geo·Lap(v)` gated by `w` | positional (M2) |
| Phantom bumps | critic-weighted smoothing | positional (M2) |
| Janus / view inconsistency | detector severity → `w` bias | positional (M2) |
| Losing true shape | `λ_distill·(v−anchor)` | regulariser (M2) |

---

## 3. Expected output — concrete numbers

### 3a. Single-pass TripoSR flow ([agd_pipeline.py](src/agd_pipeline.py))
*Floater-removal + vertex refinement only — **no** full topology repair.*

| Mesh | Score B→A | Curvature | SSIM | Components | Genus | Verdict |
|---|---|---|---|---|---|---|
| `chair_triposr.obj` | **0.630 → 0.630** | 0.002098 → 0.001186 (**−43.5%**) | 0.9481 | 2 | 8 | → unchanged |
| `CAr_triposr.obj` | **0.440 → 0.440** | 0.001906 → 0.001198 (**−37.1%**) | 0.9211 | 1 | 3 | → unchanged |

Surface curvature drops sharply and shape is preserved (SSIM ≈ 0.92–0.95,
silhouette IoU ≈ 0.997), **but the score does not move** — because ~50% of it is
topological (genus 8 / 3) and floater-removal alone left those holes intact.
This is the *honest catch* (§4).

### 3b. Iterative loop ([cli.py](src/refinement/cli.py)) — *the research path*
*Full structural repair stage runs first, so the topological half moves.*

| Mesh | loop_score B→A | Components | Faces | Verts | Repair actions |
|---|---|---|---|---|---|
| `Mr_Bean.obj` | **0.942 → 0.536** | 664 → **10** | 2,620 → 1,117 | 4,218 → 728 | merged_vertices, removed_floaters, removed_degenerate |
| `mba1.obj` | **0.913 → 0.61** | 11,141 → **1** | 84,021 → 948 | 93,572 → 728 | removed_floaters, removed_degenerate |
| `bunny.ply` (clean control) | **0.074** | 1 | — | — | *no spurious repair* (correct) |

The clean control staying at 0.074 with no edits is the discrimination
evidence: the pipeline only repairs what is actually broken.

### What the per-mesh report contains
Every run writes `reports/<name>_report.md` (see
[chair_triposr_report.md](agd_outputs/triposr/reports/chair_triposr_report.md)
for a live example) with six sections:

1. **Summary verdict** — did the score drop? (before/after table)
2. **Detection table** — how each hallucination type was caught (components,
   genus, euler char, spectral variance, roughness) with ⚠️/✓ flags
3. **Geometry change** — Chamfer, Hausdorff (HD95), normal consistency,
   angular error, curvature (mean + Wasserstein-1)
4. **Multi-view shape preservation** — silhouette IoU, SSIM, depth RMSE, edge
   IoU across all views (proves valid shape was *not* destroyed)
5. **Mitigation applied** — floaters removed, optimiser settings, curvature ↓
6. **Recommended next steps** — tailored to what is still wrong

---

## 4. The honest catch (the key research finding)

> On the TripoSR chair the score stayed **0.630 → 0.630** even though surface
> curvature dropped **43%** — because ~50% of that score is **topological**
> (genus 8, 2 components), and **Mechanism 2 (vertex moves) structurally cannot
> touch it.**

The loop score is **30% components + 20% genus + 20% spectral + 30% face
quality** ([loop.py](src/refinement/loop.py) `compute_loop_metrics`). Vertex
refinement only moves the **spectral + quality** half; the **components + genus**
half needs **Mechanism 1**. That split is *why* the single-pass chair is stuck
and the full-repair loop on Mr_Bean is not. **Measure a critic/distillation
improvement on the spectral+quality terms, not the topology terms it can't
affect.**

---

## 5. How to make it better using my research

### Lever 0 — Run the iterative loop, not just single-pass *(already built)*
The fastest win: the TripoSR one-command flow uses the single-pass pipeline,
which skips merge/hole-fill. Run the **loop** so the topology-repair stage
executes — that alone takes Mr_Bean 0.942 → 0.536:

```powershell
python src/refinement/cli.py --input-file generated_meshes/myobject_triposr.obj `
    --output-dir agd_outputs/loop_myobject --render-views --num-views 24 `
    --outer-iters 6 --use-cotangent
```

### Lever A — Make the critic (*where*) trustworthy
1. **Train the GNN critic** ([gnn_train.py](src/gnn_train.py)) on labelled
   clean-vs-hallucinated vertices; calibrate with `bunny.ply` (clean) vs
   `Mr_Bean.obj` / `mba1.obj`. Until trained, keep `use_gnn=False`.
2. **Calibrate the heuristic weights** (`CriticConfig` 0.15/0.15/0.35/0.35) on
   those calibration meshes instead of hand-setting them.
3. **Add features:** dihedral-angle variance, local thickness / SDF-sign flips
   (inside-out detection), self-intersection flags — they catch hallucinations
   the current 4 features miss.
4. **Bake detector severity into the critic** so the multi-view signal and the
   intrinsic critic share one calibrated scale (today fused by a raw `max`).

### Lever B — Make the distillation (*how to move*) smarter
1. **Replace the constant anchor with a learned prior** — the headline change.
   Today `λ_distill·(v−anchor)` is a *constant geometric pull*; the AGD design
   target is `L = L_SDS + λ·L_geom`:
   - *SDS path:* render → 2D-diffusion score → backproject gradient to vertices.
   - *Critic-gradient path:* move vertices down the trained GNN critic's gradient.
2. **Normal/tangent-space moves:** displace along the surface normal toward the
   detector-implied depth instead of isotropic Laplacian — fixes depth
   hallucinations directly, preserves tangential detail.
3. **Adaptive λ schedule:** high `λ_geo` early (denoise), ramp `λ_distill` late
   (lock the recovered shape) — currently fixed 0.7 / 0.3.
4. **Feature-preserving regulariser:** swap the uniform Laplacian for a robust /
   bilateral one (or `TaubinOptimizer`) so genuine sharp features survive.
5. **Couple to multi-view residuals:** turn silhouette/depth mismatches into
   per-vertex target *displacements* (extend `project_view_scores_to_vertices`
   from a *weight* into a *direction*).

### Lever C — Close the topological half (the open research lever)
Floater-removal is solved; **hole/tunnel closing (genus) is the gap.** Strengthen
[repair.py](src/refinement/repair.py): smarter `fill_holes` for large loops,
genus-reduction (handle/tunnel detection + cutting), and run repair **every N
iterations** (`repair_every`) instead of only the first, so geometry refinement
and topology repair reinforce each other.

### Where to plug each in

| Change | Touch |
|---|---|
| New critic features / weights | [critic.py](src/critic.py) (`HeuristicCritic.score`, `CriticConfig`) |
| Train GNN | [gnn_train.py](src/gnn_train.py), then `build_critic(use_gnn=True, …)` |
| New distillation target / energy | [optimizer.py](src/optimizer.py) `refine_mesh()` (the `step = …` line) |
| New optimizer strategy (loop intact) | add a class in [optimizers.py](src/refinement/optimizers.py) (`reset()/step()`) |
| Direction from views | [grounding.py](src/grounding.py) `project_view_scores_to_vertices()` |
| Topology / genus repair | [repair.py](src/refinement/repair.py) `repair_topology()` |

> The `MeshOptimizer` protocol (`reset`/`step`) lets you prototype a new
> distillation rule as a **new optimizer class** and pass it to
> `run_refinement_loop(..., optimizer=YourOptimizer())` without touching the loop.

---

## 6. How to run

```powershell
# Single-pass TripoSR flow (one command) — generates meshes, then refines + reports
.\scripts\run_triposr_agd.ps1 -NumViews 36 -Iterations 10 -NoRemoveBg

# Iterative research loop on one mesh (full topology repair — score actually moves)
python src/refinement/cli.py --input-file generated_meshes/myobject_triposr.obj `
    --output-dir agd_outputs/loop_myobject --render-views --num-views 24 `
    --outer-iters 6 --use-cotangent

# Ablation switches: --no-repair / --no-janus / --no-depth-anomaly
#                    --no-projection-grounding / --optimizer taubin
```

Per-run metrics land in `<output-dir>/loop_history.json`; per-mesh reports in
`agd_outputs/triposr/reports/`.

---

## One-line mental model

> **Repair fixes *connectivity* (floaters, holes) — the only way to move the
> topological half of the score. Critic + grounding mark *where* the surface is
> hallucinated; the distillation energy decides *which way and how far* those
> vertices move while an anchor keeps the true shape. The loop re-measures and
> repeats. To make it better: run the loop (not single-pass), turn the constant
> anchor into a learned prior, and close the genus gap in repair.**
