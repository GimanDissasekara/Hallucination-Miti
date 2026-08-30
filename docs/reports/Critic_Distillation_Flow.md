# AGD Flow — Geometric Critic & Distillation

> Purpose: a precise map of **where the geometric critic runs**, **what the
> distillation step actually does**, and **how the loop closes** — so the next
> step (improving both) starts from a clear picture, not the code maze.

---

## 0. Two entry points (don't confuse them)

| Entry point | File | Shape of run | When to use |
|---|---|---|---|
| **Single-pass** | `src/agd_pipeline.py` | detect → refine **once** (N inner vertex steps) → metrics → report | the TripoSR→AGD flow / `run_triposr_agd.ps1` |
| **Iterative loop** | `src/refinement/loop.py` (`run_refinement_loop`) via `src/refinement/cli.py` | **repair → render → detect → ground → refine → evaluate**, repeated with early-stop | the real AGD research loop |

Both share the *same* critic, grounding and refinement math. The loop adds the
**topology-repair** stage and **multi-view detectors** the single-pass run lacks.
Everything below describes the **loop** (the richer path); the single-pass run is
the same minus stages 1–3.

---

## 1. The loop at a glance

```
                    ┌───────────────────────────── outer iteration ─────────────────────────────┐
                    │                                                                            │
  mesh ──► [1] REPAIR ──► [2] RENDER ──► [3] DETECT ──► [4] GROUND ──► [5] REFINE ──► [6] EVAL ──┘
           topology       36 views       per-view       per-vertex      move           score +
           (structural)   RGB/depth/sil  severity       weights w       vertices       early stop
                                         (fused)         (0..1)
           repair.py      renderer.py    detectors.py    grounding.py   optimizers.py  loop.py
                                                          + critic.py    + optimizer.py
```

Source: [src/refinement/loop.py](../../src/refinement/loop.py) — `run_refinement_loop()` (the 6 stages are literally commented `Stage 1..6`).

| # | Stage | Function | What it changes |
|---|---|---|---|
| 1 | Repair | `repair_topology()` ([repair.py](../../src/refinement/repair.py)) | **topology** (merge verts, drop floaters, fill holes) |
| 2 | Render | `render_views()` ([renderer.py](../../src/renderer.py)) | nothing — produces images |
| 3 | Detect | detectors + `fuse_detections()` ([detectors.py](../../src/refinement/detectors.py)) | nothing — produces per-view severities |
| 4 | Ground | `project_view_scores_to_vertices()` + **`critic.score()`** + `build_region_weights()` | nothing — produces per-vertex weights `w` |
| 5 | Refine | `optimizer.step()` → `refine_mesh()` | **vertex positions** |
| 6 | Evaluate | `compute_loop_metrics()` | nothing — score + convergence |

**Key separation:** topology is fixed in **Stage 1** (structural); geometry is
fixed in **Stage 5** (positional). The critic/distillation work below is all about
making **Stage 4 (where to fix)** and **Stage 5 (how to move)** smarter.

---

## 2. The Geometric Critic — *where* to fix

**File:** [src/critic.py](../../src/critic.py) · **Called from:** loop Stage 4
(`scores = critic.score(mesh)`), and in the single-pass run at
`src/agd_pipeline.py` (`scores = critic.score(mesh)`).

### Input → Output
`mesh` → **`scores`**: a `(V,)` array in `[0,1]`, one anomaly value per vertex.
High = "this vertex looks hallucinated."

### How the score is built (`HeuristicCritic.score`)
A weighted blend of **4 per-vertex features**, weights from `CriticConfig`:

| Feature | What it catches | Code | Default weight |
|---|---|---|---|
| Degree anomaly | irregular valence / bad connectivity | z-score of `vertex_degree` | `w_degree = 0.15` |
| Edge-length anomaly | stretched / collapsed neighbourhoods | z-score of mean incident edge length | `w_edge_len = 0.15` |
| **Curvature anomaly** | spikes, folds, interpenetrating sheets | `1 − cos(nᵢ, mean neighbour normal)` (`_curvature_anomaly`) | `w_curvature = 0.35` |
| **Floater score** | disconnected blobs | small-component size via `scipy.csgraph` (`_component_anomaly`) | `w_component = 0.35` |

```
score = (0.15·deg + 0.15·edge + 0.35·curv + 0.35·floater) / Σweights   →  clip[0,1]
```

There is also a **`GnnCritic`** (`build_critic(use_gnn=True, gnn_checkpoint="gnn_critic.pt")`)
— a 2-layer GCN over the *same* 4 features, **trained (2026-07-03)** by
`src/gnn_train.py` to regress the heuristic score through message-passing
(val MAE = 0.024, mean Pearson r = 0.94). See the dedicated
[GNN Critic Implementation & Finetuning guide](GNN_Critic_Implementation_and_Finetuning.md).

### Then grounding turns scores → weights
[src/grounding.py](../../src/grounding.py) `build_region_weights()`:
1. keep the **top `top_fraction`** highest-scoring vertices (default 10%),
2. **expand** the mask by `expand_hops` rings (so we fix a region, not specks),
3. scale to `[min_weight, max_weight]`,
4. **fuse** the view-detector bias (`bias_weights`) via element-wise `max`.

Output **`w`** `(V,)` is the spatial gate that the refinement step multiplies into
every displacement — so only flagged regions move.

---

## 3. The Distillation / Refinement step — *how* to move

**File:** [src/optimizer.py](../../src/optimizer.py) `refine_mesh()` ·
**Wrapped by:** [src/refinement/optimizers.py](../../src/refinement/optimizers.py)
`AnchoredLaplacianOptimizer.step()` · **Called from:** loop Stage 5.

### The energy (per inner step)
```
v ← v − lr_t · ( λ_geo · Lap(v)  +  λ_distill · (v − anchor) ) · w
```

| Term | Meaning | Role |
|---|---|---|
| `Lap(v)` | Laplacian displacement (uniform or **cotangent**-weighted) | **geometry / denoise** — pulls each vertex toward its neighbours' centroid (smooths spikes & noise) |
| `(v − anchor)` | pull back toward the **anchor** (initial/repaired positions) | **distillation / fidelity** — stops smoothing from collapsing the true shape |
| `w` | per-vertex weight from Stage 4 | **spatial gate** — only flagged regions move |
| `λ_geo, λ_distill` | mix (default 0.7 / 0.3) | balance denoise vs. preserve |
| `lr_t` | step size, decays per outer iter (`lr_decay`) | aggressive early, fine-tune late |

Stability guards in `refine_mesh()`: **displacement clamping** (`clamp_fraction`
× bbox diagonal), **lr early-exit** (`lr_tol`), operators built **once** and reused.

### What "distillation" means here (and the gap)
Right now the "distillation" term is a **constant anchor pull** — a geometric
fidelity regulariser. The AGD design target (README: `L = L_SDS + λ·L_geom`) is for
this term to become a **learned prior** (e.g. Score-Distillation from a 2D diffusion
model on the renders, or the trained GNN critic's gradient). **That replacement is
the core research lever** — see §5.

---

## 4. Why the score sometimes doesn't move (the chair)

The loop's `loop_score` ([loop.py](../../src/refinement/loop.py)
`compute_loop_metrics`) is **30% components + 20% genus + 20% spectral + 30% face
quality**. On TripoSR's `chair`, ~50% of the score is **topological** (components +
genus). Stage 5 moves *vertices* — it **cannot** change components/genus. So:

- Improving **Stage 1 (repair)** moves the topological half of the score.
- Improving **critic + distillation (Stages 4–5)** moves the spectral / quality /
  surface half.

Keep this split in mind so a critic/distillation improvement is measured on the
**spectral + quality** terms, not the topology terms it can't affect.

---

## 5. Improvement levers (the actual to-do)

### A. Geometric critic — make "where" trustworthy
1. ~~**Train the GNN critic**~~ **Done (2026-07-03)** — trained by distillation
   against the heuristic score (`src/gnn_train.py`), validated in
   `gnn_critic_report.json`; see the
   [GNN Critic guide](GNN_Critic_Implementation_and_Finetuning.md). Next step
   on this lever: synthetic corrupted-mesh labels to surpass (not just match)
   the heuristic (guide §11).
2. **Calibrate the heuristic weights** (`CriticConfig` 0.15/0.15/0.35/0.35) on the
   calibration meshes instead of hand-setting them.
3. **Add features:** dihedral-angle variance, local thickness / SDF-sign flips
   (inside-out detection), self-intersection flags. These catch hallucinations the
   current 4 features miss.
4. **Bake detector severity into the critic** so the per-view multi-view signal and
   the intrinsic critic share one calibrated scale (today they're fused by a raw
   `max` in grounding).

### B. Distillation — make "how to move" smarter
1. **Replace the constant anchor with a prior target** — the headline change:
   - *SDS path:* render → 2D diffusion score → backproject gradient to vertices
     (the real `L_SDS`); or
   - *Critic-gradient path:* move vertices down the trained GNN critic's gradient.
2. **Normal/tangent-space moves:** displace along the surface normal toward the
   detector-implied depth, instead of isotropic Laplacian (preserves tangential
   detail, fixes depth hallucinations directly).
3. **Adaptive λ schedule:** high `λ_geo` early (denoise), ramp `λ_distill` late
   (lock the recovered shape) — currently fixed 0.7/0.3.
4. **Feature-preserving regulariser:** swap uniform Laplacian for a **robust /
   bilateral** Laplacian so genuine sharp features aren't washed out with the noise.
5. **Couple to multi-view residuals:** turn silhouette/depth mismatches from Stage 3
   into per-vertex target displacements (extends `project_view_scores_to_vertices`
   from a *weight* into a *direction*).

### Where to plug each in
| Change | Touch |
|---|---|
| New critic features / weights | `src/critic.py` (`HeuristicCritic.score`, `CriticConfig`) |
| Train GNN | `src/gnn_train.py`, then `build_critic(use_gnn=True, gnn_checkpoint=…)` |
| New distillation target / energy | `src/optimizer.py` `refine_mesh()` (the `step = …` line) |
| New optimizer strategy (keep loop intact) | add a class in `src/refinement/optimizers.py` implementing `reset()/step()` |
| Direction from views | `src/grounding.py` `project_view_scores_to_vertices()` |

> The `MeshOptimizer` protocol (`reset`/`step`) means you can prototype a new
> distillation rule as a **new optimizer class** and pass it to
> `run_refinement_loop(..., optimizer=YourOptimizer())` without touching the loop.

---

## 6. One-line mental model

> **Critic + grounding = a per-vertex mask of *where* the hallucinations are.
> Distillation/refine = an energy that decides *which way* and *how far* those
> masked vertices move. The loop re-measures and repeats. Topology repair is a
> separate, structural fix the vertex energy can never do.**
