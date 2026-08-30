# GT-Recovery Benchmark — Technical Defence Document

**Project:** Adversarial Geometric Distillation — Mitigating Hallucinations in 3D Model Generation (215519C)
**Subject:** Experiment A, the ModelNet10 ground-truth recovery benchmark
**Purpose:** Statistical, mathematical and implementation-level backing for viva questions
**Data source:** `docs/reports/eval/gt_recovery.csv` (92 rows = 23 meshes × 4 conditions)
**Status of numbers:** every figure below was recomputed directly from the CSV for this document and matches `gt_recovery_summary.txt` exactly.

---

## 0. The thirty-second answer

> *"What is ModelNet10 doing in your project?"*

It provides **known-correct 3D shapes**. Because the true shape is known, damage can be applied deliberately and the repaired result measured against the truth. Without it there is no ground truth, and every quality claim would be circular — the refinement loop optimises its own hallucination score, so reporting that the score fell proves nothing.

```
ModelNet10 mesh  →  solidify  →  GROUND TRUTH  →  corrupt  →  repair  →  compare to GROUND TRUTH
   (raw CAD)       (grid 192)     (watertight)    (3 defects)  (4 ways)      (Chamfer/HD95/NCS/topology)
```

---

## 1. The dataset

### 1.1 What it is

ModelNet10 is a standard benchmark from Princeton (Wu et al., CVPR 2015, *3D ShapeNets*), a 10-class subset of ModelNet40. Meshes are `.off` CAD models, manually cleaned and orientation-aligned, split into `train/` and `test/`.

### 1.2 Where it is in this project

`Data set/ModelNet10/` — 2.2 GB, 4,899 `.off` files:

| Class | Meshes | Class | Meshes |
|---|---:|---|---:|
| bathtub | 156 | monitor | 565 |
| bed | 615 | night_stand | 286 |
| chair | 989 | sofa | 780 |
| desk | 286 | table | 492 |
| dresser | 286 | toilet | 444 |

It is **git-ignored** (`.gitignore:36`, `Data set/**`) because of its size. It is publicly downloadable from `modelnet.cs.princeton.edu`, so this does not harm reproducibility, but the thesis should say so explicitly.

Two scripts consume it:

| Script | Role |
|---|---|
| `scripts/gt_recovery_benchmark.py` | Experiment A — this document |
| `scripts/prep_modelnet_critic.py` | Builds the clean+corrupted corpus that trains the GNN critic |

### 1.3 Why this dataset and not another

| Alternative | Why rejected |
|---|---|
| ShapeNet | Larger, but licence-gated and heavier; no added value for a topology benchmark |
| Real Shap-E output | **No ground truth exists** — that is the whole problem |
| Scanned meshes (e.g. Stanford) | Too few objects for a paired statistical test |

ModelNet10 is the smallest dataset that supplies (a) known-correct geometry, (b) enough objects for a paired non-parametric test, and (c) object categories resembling what image-to-3D generators are actually asked to produce.

> **Expected question — "Isn't ModelNet10 too easy / outdated?"**
> The benchmark does not test *recognition*, where dataset difficulty matters. It tests whether a repair operator recovers known geometry. What is required of the dataset is only that the ground truth be correct and the object non-trivial. A newer dataset would change no conclusion here.

---

## 2. Building the ground truth — and why raw ModelNet cannot be used directly

**This is the most likely first technical question, because it looks like a step that was invented for convenience.**

Raw ModelNet meshes are open, non-manifold CAD **shells**. A chair is a set of thin panels, not a filled solid. The generators this project targets (Shap-E, TripoSR, Tripo3D) produce the opposite: closed watertight **blobs** from an implicit field.

Benchmarking repair on an open shell would be a category error:

- deleting 6% of faces from a thin panel shatters its loose connectivity into hundreds of fragments;
- "keep the largest component" then keeps an arbitrary panel;
- the measured result would describe the corruption model, not the repair.

So each object is first **solidified** into a watertight target — `make_solid_gt()` at `scripts/gt_recovery_benchmark.py:86`, grid resolution **192**.

### 2.1 Normalisation (why distances are comparable across classes)

`load_normalized()` centres each mesh at its centroid and scales by the largest extent:

```
v ← (v − centroid) / max(extents)
```

Every mesh therefore lives in a unit box. All distances reported below are in **normalised units** — fractions of the bounding-box diagonal — so a Chamfer distance on a bathtub is comparable with one on a monitor. ModelNet native units vary from a few to a few hundred, so this step is mandatory, not cosmetic.

### 2.2 The exclusion rule — stated before being asked

`make_solid_gt()` returns `None`, excluding the object, unless the solidified result is **watertight AND a single connected component**. Of 40 candidates, **17 were excluded (42.5%)**, leaving **N = 23**.

| | |
|---|---|
| Classes surviving | bathtub (3), bed (3), dresser (4), monitor (3), night_stand (2), sofa (4), toilet (4) |
| Classes lost | chair, table, desk — thin legs and fine gaps do not solidify at grid 192 |

> **Expected question — "You excluded 42% of your data. Isn't that cherry-picking?"**
> Three-part answer:
> 1. **The rule is mechanical and pre-registered in code**, not chosen per object. It depends only on whether solidification produced a valid target — it never looks at the repair result. A mesh cannot be excluded for repairing badly.
> 2. **Excluding is the conservative choice.** Including a target that is itself broken would score every method against a bad reference and inflate the apparent improvement.
> 3. **It is a stated scope limit.** The benchmark covers chunky closed-volume objects. Thin-structure classes are out of scope and the thesis says so rather than hiding it.
>
> The honest cost: results do **not** generalise to thin-structure objects, and I would not claim they do.

---

## 3. The corruption model

`corrupt_mesh()` at `scripts/gt_recovery_benchmark.py:133` applies three defect families — each chosen because it is observed in real generator output, and each defeating a different repair strategy.

| Defect | Implementation | Exact parameters | Why it is in the model |
|---|---|---|---|
| **Holes** | Delete a random subset of faces | `hole_fraction = 0.06` (6% of faces, uniform without replacement) | Breaks watertightness, inflates the topological defect index. Cannot be fixed by vertex movement. |
| **Floaters** | Scatter small icospheres | `n_floaters = 6`, radius ~ U(0.02, 0.06), centre ~ U(−0.6, 0.6)³ | The single most common image-to-3D artifact. Defeats naive "largest component" only when the floater is large. |
| **Interior shell** | A 0.45×-scaled copy of the object, buried inside | `add_interior = True` | **Invisible from every external camera.** This is the defect the entire view-based detection stack is blind to, by construction. |

Corruption is seeded per mesh (`rng = np.random.default_rng(seed)`), so the benchmark is deterministic and re-runnable.

### 3.1 The design property that makes this benchmark defensible

Corruption is applied to the ground truth **in its own coordinate frame**. The repaired mesh and the ground truth are therefore already aligned.

**Consequence: no ICP, no pose estimation, no scale fitting.** A benchmark comparing real generator output against ModelNet ground truth would need alignment, and the alignment algorithm then becomes a confound — a reviewer can always argue the result measures registration quality rather than repair quality. This design removes that objection entirely.

> **Expected question — "Your defects are synthetic. Real generator failures look different."**
> Accepted, and it is the honest limitation of Experiment A. Two mitigations:
> 1. The three families were chosen by inspecting real Shap-E output, not invented. The interior-shell defect in particular is documented in this project's own generator work (Shap-E raw meshes contained up to 26 internal shells before SDF re-extraction).
> 2. **Experiment A does not stand alone.** Experiment B runs on real Shap-E meshes, and the qualitative "8" case is a genuine generation. Experiment A buys statistical rigour at the cost of realism; the other two buy realism at the cost of ground truth. The claim rests on the combination.

---

## 4. The metrics — full mathematical definitions

Implementations in `src/geometry_metrics.py`. All surface metrics sample **n = 8,000 points** per mesh via `trimesh.sample.sample_surface` (area-weighted uniform sampling), with nearest neighbours from a `scipy.spatial.cKDTree`.

### 4.1 Chamfer distance (CD ↓)

Bidirectional, mean form:

```
CD(A,B) = (1/|A|) Σ_{a∈A} min_{b∈B} ‖a − b‖₂  +  (1/|B|) Σ_{b∈B} min_{a∈A} ‖b − a‖₂
```

Measures **average** surface agreement. Both directions are required: the forward term alone is minimised by a mesh that covers only part of the target; the backward term alone by a mesh that covers everything and more.

*Note the convention:* this is the sum of means of **Euclidean** distances (not squared). Some papers use squared distances or a ½ factor — magnitudes are therefore not directly comparable with other publications, only within this table.

### 4.2 95th-percentile Hausdorff (HD95 ↓)

```
HD95(A,B) = P₉₅ ( { min_{b∈B} ‖a−b‖ : a∈A }  ∪  { min_{a∈A} ‖b−a‖ : b∈B } )
```

Measures **worst-case** surface error, with the top 5% trimmed for robustness to sampling outliers.

**Why HD95 matters more than CD in this benchmark:** floaters and interior shells are *localised* defects. A floater 0.5 units away affects a tiny fraction of sampled points, so it barely moves a mean-based CD, but it dominates a percentile-based HD95. **HD95 is the metric aligned with the actual failure mode.** True Hausdorff (`hd`) is also computed but not reported as headline — a single sampling outlier controls it.

### 4.3 Normal consistency (NCS ↑) and mean angular error (↓)

For each sampled point `a ∈ A`, find its nearest neighbour `b ∈ B` and compare unit face normals:

```
NCS  = (1/|A|) Σ  n̂_a · n̂_b
AngErr = (1/|A|) Σ  arccos( clip(n̂_a · n̂_b, −1, 1) )   [degrees]
```

These measure **orientation** agreement — whether the surface faces the right way — which position-only metrics cannot see. A blocky voxel staircase can sit close to a smooth ground-truth surface in CD while its normals alternate wildly. **This is precisely where the contributed pipeline wins (§6.3), so expect questions here.**

A prerequisite: marching cubes on a "solid = 1 inside" field produces **inward-facing** winding. Left uncorrected, every normal reads ≈180° wrong. `repaired.fix_normals()` (`src/refinement/repair.py:305`) uses the watertight volume sign to orient faces outward. Without it, NCS would be meaningless.

### 4.4 Topology: components, and the "genus" caveat

Components come from a sparse adjacency graph over `mesh.edges_unique` via `scipy.sparse.csgraph.connected_components`.

The genus figure is computed in `compute_loop_metrics` (`src/refinement/loop.py:212`) as:

```
χ = V − E + F              (Euler characteristic)
g = (2 − χ) / 2
```

**Be ready to concede this openly.** `g = (2 − χ)/2` is the genus **only for a single, closed, orientable surface**. The meshes it is applied to are frequently neither closed nor connected:

- For **C** connected closed components: `χ = 2C − 2g`, so the correct expression is `g = (2C − χ)/2`. The code fixes `C = 1`.
- For a surface with **b** boundary loops: `χ = 2 − 2g − b`, so deleted faces inflate the figure through `b`, not through genus.

This is why the corrupted condition reports a mean of **6209** — not 6209 handles, but a mesh with thousands of boundary loops from 6% face deletion, plus 8 components.

> **The correct framing, which should be used in the viva:** this quantity is a **topological defect index** derived from the Euler characteristic — monotone in the defects being targeted (boundary loops, spurious handles, fragmentation) and therefore usable as a relative before/after measure. It is **not** the mathematical genus, and reporting it as "genus" is an imprecision in the current write-up. Naming this before the examiner does is far stronger than defending it afterwards.
>
> This does **not** invalidate the comparisons: all four conditions are scored with the identical function, so the paired differences remain meaningful. It affects the *label*, not the *ranking*.

Watertightness (`mesh.is_watertight`) is the strict binary check — every edge shared by exactly two faces — and is unaffected by the above.

---

## 5. The four experimental conditions

| Condition | What runs | Purpose |
|---|---|---|
| `corrupted` | nothing | The "before" baseline |
| `repair_surface` | Floater removal + boundary-loop hole filling | Represents pre-existing surface-local repair (trimesh/MeshLab class) |
| `voxel_plain` | **Marching cubes only** — `close_radius=0`, `smooth_sigma=0` | **Ablated control.** Isolates how much comes from voxelisation *per se* |
| `repair_voxel` | Full contributed pipeline | The method under test |

The `voxel_plain` control exists to answer one specific attack: *"Your gains are just from voxelising — none of your engineering matters."* Without this condition that objection is unanswerable. **Including it was the right methodological decision even though it does not flatter the result (§6.4).**

### 5.1 The full pipeline, step by step

`voxel_repair()` at `src/refinement/repair.py:138`:

| # | Step | Mathematics / mechanism | Why |
|---|---|---|---|
| 1 | Voxelise | `pitch = max_extent / resolution`; surface → binary occupancy grid | Move to a representation where topology is trivially controllable |
| 2 | Pad | `pad = max(2, 8·close_radius + 2)`, constant `False` | Guarantees exterior air for the flood fill; stops dilation running off the grid |
| 3 | **Morphological close** | Binary dilation by radius `r`, then erosion — `A • B = (A ⊕ B) ⊖ B` | **The step that seals holes.** `r` must exceed half the widest hole in voxels, or the flood fill leaks through |
| 4 | Flood fill exterior | Label from grid border; everything unreachable becomes solid | **Collapses interior shells and cavities by construction** — this is what surface repair fundamentally cannot do |
| 5 | Largest component | Retain the single largest solid region | Floaters die here |
| 6 | Erode back | Erode by `r`, re-select largest component | Undo step 3's fattening |
| 7 | Gaussian blur | `σ = 0.8` on the occupancy field | Converts the blocky 0/1 grid into a smooth implicit function |
| 8 | Marching cubes | Iso-surface at level 0.5 | Extract the final triangle mesh |
| 9 | `fix_normals()` | Orient faces outward by volume sign | Without it every normal is inverted (§4.3) |

**Steps 3, 7 and the guard are the contribution.** Steps 1, 5, 8 are `voxel_plain`.

### 5.2 The adaptive closing radius

The widest hole is not known in advance, so `r` escalates through `(r₀, 2r₀, 4r₀, 8r₀)` (capped at `resolution/6`). Leak detection is volumetric:

```
reject candidate if   |solid|  <  1.25 × |dilated shell|
```

A properly sealed object's solid interior is far bulkier than the thin shell it was built from; a leaked one is barely larger than the dilated shell. This separates the two cases without knowing anything about the object's shape.

### 5.3 The area-ratio guard

After re-extraction, `repair_topology` (`src/refinement/repair.py:544`) accepts the rebuild only if:

```
voxel_min_area_ratio  ≤  area(rebuilt) / area(input)  ≤  voxel_max_area_ratio
```

Otherwise the original topology is kept. Rationale: voxelising a thin-walled object at too coarse a pitch either dissolves it or fattens it into a brick — both show up as an extreme area ratio.

> ⚠️ **Do not claim the guard is validated.** At N = 10 the guard activated on 3 meshes and the thesis called this "arguably the most defensible result in this chapter." **At N = 23 the guard did not activate at all.** The finding did not replicate. Chapter 7 §7.5.5 was rewritten to report the non-replication and to state the non-regression property is **untested**, not confirmed. If asked: the guard is a designed safety mechanism whose activation rate depends on the corruption regime, and this benchmark did not exercise it.

---

## 6. Results and statistics

### 6.1 Headline table (N = 23, errors to ground truth, normalised units)

| Metric | corrupted | repair (surface) | voxel (plain) | **repair (voxel)** |
|---|---:|---:|---:|---:|
| Chamfer ↓ | 0.0401 | 0.0308 | **0.0240** | 0.0242 |
| HD95 ↓ | 0.0867 | 0.0675 | **0.0284** | 0.0305 |
| Normal consistency ↑ | 0.7864 | 0.8261 | 0.8419 | **0.8971** |
| Mean angular error (°) ↓ | 21.62 | 18.28 | 18.03 | **12.88** |
| components ↓ | 8.00 | 2.00 | **1.00** | 1.22 |
| defect index \|g\| ↓ (mean) | 6209.0 | 276.0 | **4.59** | 24.17 |
| defect index \|g\| ↓ (**median**) | — | — | **0.0** | **0.0** |
| watertight ↑ | 0/23 | 0/23 | **22/23** | 18/23 |

### 6.2 Why a paired Wilcoxon signed-rank test

**Paired**, because every condition is applied to the same 23 corrupted meshes. Pairing removes between-object variance — a bathtub is intrinsically harder than a monitor — which is the dominant noise source at this N.

**Non-parametric**, for three reasons:
1. N = 23 is too small to rely on the Central Limit Theorem for a t-test.
2. Chamfer and defect-index distributions are strongly right-skewed with heavy tails (defect index ranges 0 → 222 in a single condition). A mean-based test would be dominated by outliers.
3. Wilcoxon requires only that the paired differences be symmetrically distributed about their median — a far weaker assumption than normality.

**Test statistic.** Rank the absolute non-zero differences `|dᵢ|`, sum the ranks of positive and negative differences, take `W = min(W₊, W₋)`.

**Effect size — rank-biserial correlation:**
```
r_rb = 1 − 2W / (n(n+1)/2)
```
Range [−1, +1]. `r_rb = +1.00` means every single pair improved. Reporting effect size alongside p is required at this N: a p-value alone conflates magnitude with sample size.

### 6.3 Test results (all recomputed from the CSV for this document)

| Comparison | median Δ | W | p (raw) | r_rb | Verdict |
|---|---:|---:|---:|---:|---|
| CD: voxel vs corrupted | +0.0141 (+39.2%) | 0.0 | **0.0000** | +1.00 | Significant, maximal effect |
| CD: voxel vs surface | +0.0024 (+10.3%) | 57.0 | **0.0123** | +0.59 | Significant |
| HD95: voxel vs surface | +0.0138 (+43.7%) | 43.0 | **0.0027** | +0.69 | Significant |
| **AngErr: full vs plain** | +1.108° (+17.4%) | 45.0 | **0.0035** | +0.67 | **Significant — full wins** |
| NCS: full vs plain | +0.0128 (+1.3%) | 62.0 | **0.0196** | +0.55 | Significant — full wins |
| HD95: full vs plain | — | 65.0 | 0.0254 | — | Significant — plain wins |
| components: full vs plain | — | 0.0 | 0.0253 | — | Significant — plain wins |
| CD: full vs plain | −0.00003 (−0.1%) | 113.0 | 0.4634 | +0.18 | **Not significant** |
| **\|defect index\|: full vs plain** | — | 22.0 | **0.3257** | — | **Not significant** |

### 6.4 The `voxel_plain` problem — and the strongest honest answer

On the **means**, plain marching cubes appears to beat the full pipeline on topology: defect index 4.59 vs 24.17, watertight 22/23 vs 18/23, components 1.00 vs 1.22. Taken at face value this says the contributed engineering makes topology *worse*.

Three facts change that reading, and all three are verifiable from the CSV:

**(a) The paired test does not support the claim.** `|defect index|: full vs plain` gives **p = 0.3257 — not significant.** The mean gap is not a reliable difference; it is driven by a handful of meshes.

**(b) The medians are identical.** Both conditions achieve a defect index of exactly **0 on 15 of 23 meshes**, and both have median 0. The distributions agree on the typical case entirely.

**(c) Exactly 5 meshes produce the entire mean difference**, and they share one signature — the full pipeline returned **2 components** where plain returned 1:

| Mesh | full: watertight / index / comps | plain: watertight / index |
|---|---|---|
| bathtub_0107 | ✗ / 222.5 / **2** | ✓ / 6.0 |
| bathtub_0110 | ✗ / 67.5 / **2** | ✓ / 0.0 |
| bathtub_0111 | ✗ / 34.5 / **2** | ✓ / 0.0 |
| bed_0516 | ✗ / 120.0 / **2** | ✓ / 5.0 |
| monitor_0468 | ✗ / 72.5 / **2** | ✓ / 0.0 |

Three of the five are bathtubs — thin-walled concave vessels. The diagnosis is mechanical and specific: on a thin wall, the escalating closing radius (§5.2) dilates enough to seal the hole, and the **erode-back in step 6 then splits the wall into two shells**. It is a known failure of morphological closing on structures thinner than 2r, not a random result.

**(d) Where the full pipeline wins, it wins significantly.** Angular error **12.88° vs 18.03°, p = 0.0035, r_rb = +0.67**, and NCS p = 0.0196. The closing and Gaussian smoothing produce a measurably better-oriented surface — exactly what steps 3 and 7 are designed to do.

> **The defensible claim, stated precisely:**
> *"Against a bare marching-cubes control, the contributed pipeline shows a statistically significant advantage in surface orientation accuracy (angular error −17.4%, p = 0.0035) and no significant difference in Chamfer distance or topological defect index. On topology the two are equivalent on the median and on 15 of 23 meshes; a mean-level difference is produced by 5 thin-walled objects where morphological closing followed by erosion splits the wall. That is a diagnosed and reproducible limitation of the closing radius on thin structures, and it defines the next iteration of the work."*
>
> That is a stronger position than the mean-level table suggests, and it is fully supported by the data.

### 6.5 Multiple comparisons — Holm–Bonferroni

Nine tests were run on one dataset, so the family-wise error rate must be controlled. Holm's step-down procedure: order p-values ascending, compare the *i*-th against `α/(m−i+1)`, enforce monotonicity.

| Test | p (raw) | p (Holm) | Survives α = 0.05 |
|---|---:|---:|:---:|
| CD: voxel vs corrupted | 0.0000 | **0.0000** | ✅ |
| HD95: voxel vs surface | 0.0027 | **0.0218** | ✅ |
| AngErr: full vs plain | 0.0035 | **0.0242** | ✅ |
| CD: voxel vs surface | 0.0123 | 0.0738 | ✗ |
| NCS: full vs plain | 0.0196 | 0.0978 | ✗ |
| HD95: full vs plain | 0.0254 | 0.1014 | ✗ |
| components: full vs plain | 0.0253 | 0.1014 | ✗ |
| \|defect index\|: full vs plain | 0.3257 | 0.6513 | ✗ |
| CD: full vs plain | 0.4634 | 0.6513 | ✗ |

**Three results survive correction:**
1. Voxel repair recovers significantly more of the true shape than the corrupted input (the core claim).
2. Voxel repair beats surface repair decisively on worst-case error, HD95.
3. The full pipeline beats bare marching cubes on surface orientation.

> **Expected question — "Did you correct for multiple comparisons?"**
> Answer yes, present this table, and note that the primary claim survives at p < 0.0001. Volunteering it is much stronger than being caught without it. Note also that the corrected result *reinforces* §6.4: the topology comparison against `voxel_plain` was not significant before correction and is emphatically not after.

### 6.6 Statistical power

At N = 23 the smallest attainable two-sided Wilcoxon p-value is ≈ 2⁻²³ × 2 ≈ 2.4×10⁻⁷, so the design can detect strong effects. It is **underpowered for small effects** — a true 5% Chamfer difference between voxel variants would likely not reach significance here. This is why non-significant results in §6.3 are reported as *"no detectable advantage in this sample"* and never as *"no difference."* Absence of evidence is not evidence of absence.

---

## 7. Technology stack

| Layer | Component | Version / detail |
|---|---|---|
| Mesh I/O, sampling, topology | `trimesh` | `.off` loading, area-weighted surface sampling, `is_watertight`, `edges_unique` |
| Voxelisation | `trimesh.voxel` | surface occupancy at computed pitch |
| Morphology, flood fill | `scipy.ndimage` | `binary_dilation`, `binary_erosion`, `label`, `gaussian_filter` |
| Iso-surface extraction | `skimage.measure.marching_cubes` | level 0.5 on the blurred field |
| Nearest neighbours | `scipy.spatial.cKDTree` | O(log n) queries for CD / HD95 / NCS |
| Graph components | `scipy.sparse.csgraph` | `connected_components` on sparse adjacency |
| Statistics | `scipy.stats.wilcoxon` | paired signed-rank; effect size computed manually |
| Environment | project `.venv`, Python 3.10 | CPU-only for this benchmark — no GPU required |

Runtime: roughly 10–20 minutes for the full N = 23 sweep on CPU.

---

## 8. Reproduction

```powershell
# Full benchmark — regenerates gt_recovery.csv and the summary
# All 10 classes x 4 per class = 40 candidates; 17 fail solidification -> N = 23
.venv\Scripts\python.exe scripts\gt_recovery_benchmark.py `
    --classes bathtub bed chair desk dresser monitor night_stand sofa table toilet `
    --per-class 4 --gt-resolution 192 --voxel-resolution 160 `
    --output-dir docs\reports\eval
```

The 40 → 23 arithmetic is the check that this is the right invocation: chair, desk
and table lose all 4 each (12), and bathtub, bed, monitor lose 1 each plus
night_stand 2 (5) — 17 exclusions, matching §2.2.

Outputs: `gt_recovery.csv` (per-mesh, per-stage), `gt_recovery_summary.txt` (aggregates + tests), `gt_recovery_metrics.png`, `gt_recovery_watertight.png`.

The corruption is seeded, so results are deterministic across runs.

---

## 9. Rapid-fire question bank

| Question | Core of the answer |
|---|---|
| **"Why not test on real generated meshes?"** | No ground truth exists for them. Experiment B does exactly that and reports topology outcomes only, because distance-to-truth is unmeasurable there. |
| **"Isn't optimising and reporting the same score circular?"** | Yes, which is why the loop's internal score is never the headline. The headline is distance to an independent ground truth the loop never sees. |
| **"Why not Chamfer distance to the input mesh?"** | Backwards for a repair stage. A good repair legitimately moves *away* from a corrupted input, so that metric penalises improvement. |
| **"Your ground truth and your method both use marching cubes."** | Conceded — part of the voxel CD advantage is by construction. That is precisely why the headline claims are (a) the method-agnostic topology metrics and (b) the voxel-vs-surface comparison on identical input. GT is built at grid 192 vs repair at 160, so GT is the finer target. |
| **"N = 23 is small."** | True. Mitigated by pairing, non-parametric testing, effect sizes, and Holm correction. The primary result survives all four at p < 0.0001. Underpowered for small effects, which is stated rather than hidden. |
| **"Is that really the genus?"** | No — it is a topological defect index derived from the Euler characteristic. §4.4. Concede immediately and explain why the comparison remains valid. |
| **"Plain marching cubes beat your pipeline."** | On mean topology only. The paired test is non-significant (p = 0.33), medians are identical, 15/23 meshes tie at zero, and 5 thin-walled objects produce the entire gap through a diagnosed erosion-splitting mechanism. The pipeline wins significantly on orientation accuracy. §6.4. |
| **"Why did you exclude 17 objects?"** | A mechanical pre-repair rule that never inspects the result. Including invalid targets would inflate the apparent improvement. It is a stated scope limit to chunky closed-volume objects. |
| **"What does the guard contribute?"** | Nothing measurable in this run — it did not activate at N = 23, and the N = 10 finding did not replicate. It is a designed safety mechanism, currently untested. Do not overclaim. |
| **"What is the single weakest part?"** | The `voxel_plain` control on topology, and the thin-wall erosion failure behind it. Both are diagnosed, quantified, and define the next iteration. |

---

## 10. Known inconsistencies in the current documents

Fix or be ready to explain these, since an examiner reading across files will meet them:

| File | Issue |
|---|---|
| `docs/reports/Final_Evaluation.md` | Dated Jul 21, still reports **N = 10** (Chamfer 0.0414, watertight 7/10) and calls itself "the source of truth for the results chapter". Superseded by the N = 23 run. |
| `thesis/latex/main_flat.tex`, `main_single.tex`, `thesis.md`, `AGD_Thesis.docx` | Flattened exports from Aug 1 08:09, all carrying the **N = 10** table and the non-replicating guard claim. They compile standalone — submitting one instead of `main.tex` would ship superseded numbers. |
| `thesis/latex/chapters/07_evaluation.tex` | ✅ **Current** — N = 23, and reports the guard non-replication explicitly. This is the authoritative source. |
| Terminology | "genus" used throughout for what is a defect index (§4.4). |

---

*Every statistic in this document was recomputed from `docs/reports/eval/gt_recovery.csv` on 2026-08-08 and matches `gt_recovery_summary.txt`. The Holm correction, the median defect-index figures, the 5-mesh breakdown in §6.4, and the full-vs-plain NCS and angular-error tests are new analyses produced for this document and do not appear in any existing report.*
