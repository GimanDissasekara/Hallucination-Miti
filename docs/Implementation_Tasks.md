# AGD — Open Implementation Tasks

Engineering and evaluation work still outstanding, derived from the section-C
review of the built system against the proposal. **Thesis-writing/terminology
items are deliberately excluded** — everything here is code or a re-run.

Each task states *why it matters to the research claim*, not just what to
change: a task that does not move an objective or close a viva risk should not
be done at this stage.

Tasks T1–T5 come from the section-C review. **T6–T9 were found by a separate
audit of the repository** (own gap-analysis plan, test coverage, repo state) and
were not on that list.

| ID | Task | Priority | Effort | Blocks |
|----|------|----------|--------|--------|
| T6 | Give the test suite actual assertions and loop coverage | **P0** | ~4 h | Safety net for T1/T3 |
| T1 | Clamp cotangent weights + reproduce the multi-hour hang | **P0** | ~2 h | Live viva demo |
| T2 | Add the unweighted / unrepaired Laplacian ablation row | **P0** | ~3 h | Objective 4 |
| T7 | Remove the 2.4 GB torch wheel from git history | **P1** | ~1 h | Submitting/cloning the repo |
| T3 | Switch geometry guard to silhouette/visible area | **P1** | ~5 h | Any further in-loop interior editing |
| T4 | Retrain GNN critic on synthetic-corruption ground truth | **P1** | ~6 h | Critic novelty claim |
| T8 | Commit pending `requirements.txt` + pin versions | **P2** | ~30 m | Reproducibility |
| T9 | Decide: run the GSO benchmark, or formally drop it | **P2** | ~6 h *or* ~0 | Objective 4 dataset claim |
| T5 | Generator coverage for volumetric repair + benchmark | **P2** | ~4 h | Generator-agnosticism claim |

Suggested order: **T6 → T1 → T2 → T7 → T3 → T4 → T8 → T9 → T5**.

T6 goes first because it is the safety net every other task's acceptance
criteria depend on — as written today, "the tests still pass" means almost
nothing (see T6). T1 and T2 are self-contained and carry the highest
risk-to-effort ratio. T3 should land before T4, because retraining the critic
shifts *where* the loop edits and the guard has to be trustworthy when that
happens. T9 is a decision to make early even if the work lands late. T5 is
optional if time runs short.

---

## T1 — Clamp cotangent weights and reproduce the pathological slowdown

**Priority: P0 (correctness + demo risk)**

### Why it matters
`docs/reports/Final_Evaluation.md` §3.2 records that mesh `gen_e29fa5cedab8`
took *hours* in a single `cot_laplacian` condition. It is currently written up
as "a performance bug, flagged as an issue to fix." If it recurs during a live
demonstration the system appears to hang with no explanation. It is also the
only known unexplained failure mode in the pipeline.

### Current state
`build_cotangent_weights` in [optimizer.py:49-79](../src/optimizer.py#L49-L79):

- [line 67](../src/optimizer.py#L67) floors the cross-product norm at `1e-12`,
  which prevents division by zero **but permits a cotangent up to ~1e12**;
- [line 76](../src/optimizer.py#L76) clips negatives to zero (the standard
  clamped-cotan scheme) — there is **no upper bound and no `isfinite` filter**.

A sliver triangle (near-zero area, near-collinear vertices) therefore emits an
enormous finite weight that dominates every row of `W` it touches.

### Steps
1. **Reproduce in isolation.** Repro mesh is already on disk at
   `src/ablation_input/gen_e29fa5cedab8.obj` (decimated copy:
   `src/ablation_input_dec/`). Write a throwaway script that loads it, calls
   `build_cotangent_weights`, and reports: face-area histogram, min/max/percentile
   of the raw cotangents, count of non-finite entries, and `W` row-sum extremes.
2. **Confirm the mechanism before fixing.** Time `refine_mesh(..., use_cotangent=True)`
   on this mesh vs. a healthy one, and check whether the cost is in weight
   construction, the sparse solve, or the `AnchoredLaplacianOptimizer` inner
   loop ([optimizers.py](../src/refinement/optimizers.py)). Do not assume the
   sliver hypothesis is right — record what the profile actually shows.
3. **Add the numerical clamp** in `_cot`: bound the cotangent to a finite range
   (an angle-based bound is the principled choice — `cot(1°) ≈ 57` — rather than
   an arbitrary magic number), then `np.nan_to_num` the result.
4. **Drop degenerate faces** before building `W`: filter triangles whose area is
   below a relative epsilon (scaled to the mesh's bounding-box diagonal, so the
   threshold is not unit-dependent).
5. **Log when it fires** — count the clamped/dropped entries and emit one
   `logger.info` line, so a future occurrence is visible rather than silent.

### Acceptance criteria
- [ ] The repro script demonstrates the pathology and prints the triggering
      mesh property.
- [ ] `cot_laplacian` on `gen_e29fa5cedab8` completes in wall-clock time
      comparable to the other meshes in the ablation set.
- [ ] Cotangent output on healthy meshes is numerically unchanged (verify
      against a stored `W` from a clean mesh — the clamp must not silently alter
      existing results).
- [ ] `tests/smoke_test.py` still passes.
- [ ] `Final_Evaluation.md` §3.2 caveat is updated from "issue to fix" to the
      root cause and the fix.

---

## T2 — Add the unweighted / unrepaired Laplacian ablation row

**Priority: P0 (weakest evidence gap, cheapest fix)**

### Why it matters
Objective 4 claims "comparison against baseline models." The current evidence is
a literature comparison table plus internal ablations — **no baseline was run as
actual code**. Reproducing Hallo3D is out of scope, but the honest floor
("plain Laplacian smoothing, no critic weighting, no topology repair") is one
new condition and directly answers the examiner's question: *what does AGD's
machinery actually buy over naive smoothing?*

### Current state
Conditions in [ablation.py:86-134](../src/ablation.py#L86-L134):

| id | critic weighting | repair | Laplacian |
|----|-----------------|--------|-----------|
| `baseline` | — | — | none (skips refinement entirely) |
| `heuristic_6v` | yes | yes | uniform |
| `cot_laplacian` | yes | yes | cotangent |
| `gnn_6v` | yes (GNN) | yes | cotangent |
| `gnn_voxel` | yes (GNN) | yes + voxel | cotangent |

The gap: nothing sits between "do nothing" and "full pipeline minus the
cotangent operator." `repair_topology=True` is **hardcoded** at
[ablation.py:262](../src/ablation.py#L262) for every condition, and
`AblationCondition` has no field for weighting.

### Steps
1. Add two fields to `AblationCondition`
   ([ablation.py:64-82](../src/ablation.py#L64-L82)):
   `repair: bool = True` and `uniform_weights: bool = False`.
2. Wire `repair` into `RefinementLoopConfig(repair_topology=cond.repair, ...)`
   at [ablation.py:262](../src/ablation.py#L262).
3. Wire `uniform_weights`: when set, pass `min_weight=1.0, max_weight=1.0` into
   the loop config. `build_region_weights`
   ([grounding.py:26-59](../src/grounding.py#L26-L59)) then returns a constant
   1.0 for every vertex — the critic's output is computed but has **no effect**,
   which is exactly the intended "no weighting" semantics. Verify this
   empirically (assert `weights.std() == 0`) rather than trusting the reading.
4. Insert the new condition immediately after `baseline`, so the table reads as
   a monotone ladder:
   ```python
   AblationCondition(
       id="naive_laplacian",
       description="Uniform Laplacian, no critic weighting, no topology repair",
       num_views=6,
       use_gnn=False,
       use_cotangent=False,
       repair=False,
       uniform_weights=True,
   )
   ```
5. Re-run the ablation over the existing mesh set and regenerate the results
   table in `docs/reports/Final_Evaluation.md`.

### Acceptance criteria
- [ ] `naive_laplacian` appears in the ablation CSV with the same columns as
      every other condition.
- [ ] Its `components_after` / `genus_after` are **unchanged from before** —
      this is the point of the row: vertex smoothing provably cannot alter
      topology, so the naive baseline should visibly fail to fix the defects the
      full pipeline fixes. If topology *does* change, something is leaking and
      must be investigated before publishing the row.
- [ ] Report the numbers as measured — including any case where the naive
      baseline is competitive on the scalar score. A baseline that looks good on
      a bad metric is itself a finding about the metric.

---

## T3 — Guard on visible/silhouette area, not total surface area

**Priority: P1 (blocks future work)**

### Why it matters
The geometry-preservation guard is what lets the loop claim it can never return
a worse mesh than its input. It currently measures **total surface area**, which
counts interior shells and hidden geometry. A legitimate future fix that deletes
an internal shell would register as a large "loss" and be wrongly disqualified —
so the guard, as built, actively blocks the interior-repair direction the
project is heading in.

### Current state
- [`_reference_areas`](../src/refinement/loop.py#L294) — establishes the growth
  reference (raw `mesh.area`) and the loss reference (area of a lightly smoothed
  copy, to avoid charging roughness removal as destruction).
- [`_geometry_loss`](../src/refinement/loop.py#L329) /
  [`_geometry_growth`](../src/refinement/loop.py#L347) — both `mesh.area`.
- Silhouette masks already exist in the loop: renders are keyed `*_silhouette`
  and unpacked at [loop.py:609](../src/refinement/loop.py#L609).

The smoothed-copy reference is a genuine refinement, but it is still *total*
area. No silhouette-based guard exists anywhere.

### Steps
1. Add a silhouette-area measurement: mean foreground-pixel fraction across the
   rendered views (the masks are already produced — reuse them, do not re-render).
2. Establish the baseline. **This is the real work**: the guard baseline is set
   at [loop.py:465](../src/refinement/loop.py#L465), *before* the first render.
   Either render once at iteration 0 purely to seed the silhouette baseline, or
   defer guard activation to the first iteration that has renders. Pick one and
   document why.
3. Keep total area as a **secondary** signal rather than deleting it. Silhouette
   area is blind in the opposite direction: a mesh crumpled into fuzz *behind* a
   preserved outline scores fine on silhouette. The guard should disqualify on
   either signal. Note this trade-off in the config docstring — it is the
   interesting methodological point, not an implementation detail.
4. Handle the no-render path (`render_views=False`) by falling back to the
   current total-area behaviour.
5. Re-verify guard thresholds. `max_geometry_loss=0.12` / `max_geometry_growth=0.15`
   were tuned against total area and almost certainly do not transfer — re-tune
   against the ablation set and record the new values with evidence.

### Acceptance criteria
- [ ] A synthetic test where an interior shell is deleted: silhouette guard
      passes it, total-area guard would have blocked it. This is the regression
      that justifies the whole task.
- [ ] A synthetic test where a real external part (e.g. a petal) is deleted: the
      guard still blocks it.
- [ ] Existing ablation results do not regress: no condition that previously
      returned an improved mesh now returns the unedited input.

---

## T4 — Retrain the GNN critic on synthetic-corruption ground truth

**Priority: P1 (strengthens the central novelty claim)**

### Why it matters
The GNN critic is currently capped by the heuristic it was distilled from — it
can approximate the heuristic (val Pearson r = 0.94) but by construction cannot
be *better* than it. That caps the contribution of the learned critic. The
synthetic corruptions already generated for the GT benchmark know exactly which
vertices are defective; that information is being thrown away.

### Current state
- [gnn_train.py:99](../src/gnn_train.py#L99) — `target = critic.score(mesh)`.
  The module docstring states it outright: *"There is no ground-truth
  hallucination mask, so the heuristic critic's continuous score is the only
  available supervision."*
- [prep_modelnet_critic.py](../scripts/prep_modelnet_critic.py) — generates
  `spike` / `hole` / `floater` corruptions, but writes **mesh files only**. The
  per-vertex provenance it implicitly has is discarded.

### Steps
1. Modify each corruption function in `prep_modelnet_critic.py` to also return a
   per-vertex boolean label array:
   - `corrupt_spike` — the displaced vertices;
   - `corrupt_floater` — the appended blob's vertices;
   - `corrupt_hole` — the boundary ring left by the deleted patch.
   Save as an `.npy` sidecar next to each mesh. Clean meshes get an all-zero
   array.
2. Load sidecar labels in `_load_examples`
   ([gnn_train.py:77-105](../src/gnn_train.py#L77-L105)) when present, falling
   back to the heuristic target when absent — so the existing corpus stays
   usable and the change is reversible.
3. Switch the objective for labelled examples from MSE-against-continuous to a
   binary objective (BCE-with-logits), keeping the 4-feature input and
   2-round message-passing architecture unchanged so the comparison is clean.
4. Change the reported metrics: Pearson r is meaningless against binary labels.
   Report **average precision** and **ROC-AUC**, held out per-mesh (keep the
   existing per-mesh split — per-vertex splitting would leak a mesh's geometry
   across train/val).
5. Retrain, then compare **three** critics on held-out corrupted meshes:
   heuristic, distilled GNN (current `gnn_critic.pt`), GT-trained GNN. Keep the
   old checkpoint — do not overwrite it.
6. Re-run the ablation with the new checkpoint (`gnn_6v`, `gnn_voxel`).

### Acceptance criteria
- [ ] Labels are verified by eye on at least one mesh per corruption type before
      any training run — a mislabelled corpus produces a confidently wrong critic.
- [ ] Three-way critic comparison table exists, on held-out meshes.
- [ ] The old checkpoint is preserved and the report states which checkpoint
      produced which result.
- [ ] **If the GT-trained critic does not beat the distilled one, report that.**
      A negative result here is publishable and honest; silently keeping the
      better number is not. Note the domain-gap caveat either way: synthetic
      ModelNet corruptions are not generator hallucinations, and the thesis
      should say so.

---

## T5 — Generator coverage for volumetric repair

**Priority: P2 (optional — scope depends on time remaining)**

### Why it matters
Volumetric re-extraction is the best-performing interior fix in the GT
benchmark, but the evidence base for it is Shap-E plus synthetic ModelNet
corruption. The claim of generator-agnosticism is currently unevidenced rather
than disproven.

### Current state — read carefully before changing anything
This item is **already partly done**, and one part of the original suggestion is
contradicted by a deliberate design decision:

- [app.py:474](../server/app.py#L474) —
  `voxel_repair=(opts["generator"] not in ONLINE_GENERATORS)`. Volumetric repair
  is **already on by default** for local generators. It is not "gated/optional"
  in the shipped path.
- **Tripo3D is excluded on purpose**, with the rationale written at
  [app.py:472-473](../server/app.py#L472-L473): its meshes are already clean and
  would only lose detail to voxelisation. Do not flip this on without evidence —
  measure first.
- **TripoSR is no longer a selectable generator.** `GEN_SCRIPTS`
  ([app.py:65-68](../server/app.py#L65-L68)) and the frontend
  ([UploadPanel.jsx:5-8](../frontend/src/components/UploadPanel.jsx#L5-L8)) list
  only `shape-e` and `tripo3d`. The `.venv-triposr` folder name is a historical
  leftover. Any TripoSR task is moot unless it is re-added as a generator.
- The library defaults remain `False`
  ([loop.py:137](../src/refinement/loop.py#L137),
  [repair.py:35](../src/refinement/repair.py#L35)) — only the server enables it.
- **The GT benchmark cannot simply "be re-run per generator."**
  [gt_recovery_benchmark.py](../scripts/gt_recovery_benchmark.py) has no
  generator axis at all: it corrupts ModelNet10 solids synthetically
  ([lines 262-283](../scripts/gt_recovery_benchmark.py#L262-L283)) and compares
  `voxel=False` vs `voxel=True`. Real generator outputs have **no ground truth**,
  so chamfer-to-GT is undefined for them.

### Steps
1. **Do not change the Tripo3D default yet.** First run an A/B on a handful of
   real Tripo3D outputs: `voxel_repair` on vs. off, reporting components, genus,
   watertightness, and visual inspection. Change the default only if the data
   supports it; if it does not, the existing exclusion is correct and should be
   cited as a measured decision rather than an assumption.
2. Add a `--mesh-dir` mode to the GT benchmark that runs the surface-vs-voxel
   repair comparison over real generator outputs, reporting **topology metrics
   only** (components / genus / watertight). Explicitly omit CD/Hausdorff in this
   mode — there is no GT, and reporting distance-to-input as if it were accuracy
   is the exact trap already documented in `Final_Evaluation.md` §1.
3. Run it across the available Shap-E and Tripo3D outputs in `agd_outputs/` and
   `generated_meshes/`.
4. Fold the result into the evaluation report as a generator-coverage subsection.

### Acceptance criteria
- [ ] Tripo3D A/B numbers exist, and the shipped default matches what they show.
- [ ] `--mesh-dir` mode reports topology metrics only, with the absence of GT
      stated in the output header (not just in the code).
- [ ] The generator-agnosticism claim in the thesis is scoped to exactly the
      generators actually measured.

---

## T6 — Give the test suite actual assertions and loop coverage

**Priority: P0 (do this first — everything else depends on it)**

### Why it matters
Every other task in this document has an acceptance criterion of the form
"existing behaviour does not regress." There is currently **no mechanism that
can detect a regression.**

### Current state
[tests/smoke_test.py](../tests/smoke_test.py) is a print script, not a test:

- **Zero assertions.** It computes values and prints them. The final line
  `print("All tests passed.")` executes unconditionally — the script can only
  fail by raising an exception, never by producing a wrong number.
- **Covers `discriminator`, `renderer`, `geometry_metrics` only.** It does not
  import `refinement/loop.py`, `refinement/repair.py`, `refinement/optimizers.py`,
  `critic.py`, `grounding.py`, or `optimizer.py` — i.e. **none of the modules
  T1, T2, T3 and T4 modify.**
- The only other file in `tests/` is a notebook.

So the criterion "`tests/smoke_test.py` still passes" that appears under T1 is
close to meaningless as written. This task fixes that; T1's criterion should be
read as depending on it.

### Steps
1. Convert the existing script to real assertions with known-good expected
   values and explicit tolerances (record the current outputs as the baseline —
   but sanity-check each one is actually correct before freezing it, rather than
   enshrining a bug).
2. Add unit tests for the modules the other tasks touch, prioritising the
   invariants those tasks could break:
   - **`build_cotangent_weights`** — symmetry, non-negativity, all-finite
     output, and correct weights on a known triangle where the cotangent can be
     computed by hand. (This is the T1 regression net.)
   - **Geometry-preservation guard** — deleting a real part is blocked; a
     no-op edit is allowed. (This is the T3 regression net.)
   - **`remove_small_components`** — floaters removed, largest component always
     kept.
   - **`build_region_weights`** — returns constant weights when
     `min_weight == max_weight` (the assumption T2 relies on).
   - **`repair_topology`** — voxel path on/off both return a valid mesh, and the
     area-ratio rejection actually triggers on a thin-walled input.
3. Add one end-to-end test: a small deliberately-corrupted mesh through
   `run_refinement_loop` with rendering off, asserting the loop terminates,
   returns a valid mesh, and never returns something worse than its input
   (the core guard guarantee).
4. Make it runnable as one command (`pytest tests/`) and record that command in
   the README.

### Acceptance criteria
- [ ] `pytest tests/` exits non-zero when a deliberately introduced bug is
      present — verify by actually breaking something on a scratch branch and
      confirming the suite catches it. An untested test suite is the same
      problem one level up.
- [ ] Loop, repair, guard, critic and grounding all have at least one test.
- [ ] Runs without a GPU and without network access, in under ~2 minutes.

---

## T7 — Remove the 2.4 GB torch wheel from git history

**Priority: P1 (repo is currently impractical to clone or submit)**

### Why it matters
`torch-2.12.0+cu126-cp310-cp310-win_amd64.whl` (2.44 GB) is **tracked in git**
(confirmed via `git ls-files`), and the pack is **2.81 GiB** — essentially all of
it this one file. The project's own 3-day plan (Day 3, item 4) said to delete it
or add it to `.gitignore`; **neither was done** — it is not matched by any
`.gitignore` rule.

### Steps — read the warning first
> **This rewrites history.** Take a full backup copy of the repo folder before
> starting, and confirm no one else has a clone that would be invalidated.

1. Back up the repo directory (a plain filesystem copy is fine, and is the
   thing that makes this recoverable).
2. Move the wheel somewhere outside the repo — it is still needed to install
   CUDA torch into the venv, so **do not simply delete it**.
3. Add `*.whl` to `.gitignore`.
4. `git rm --cached` the wheel and commit. **Note this does not shrink the
   repo** — the blob stays in history. Verify with `git count-objects -vH`.
5. To actually reclaim the 2.4 GB, rewrite history with `git filter-repo`
   (preferred) or BFG, then force-push. Only do this if the remote is yours
   alone.
6. Document in the README where the wheel is expected to live and how to
   install it.

### Acceptance criteria
- [ ] Backup taken and verified before any history rewrite.
- [ ] `git count-objects -vH` shows a pack in the low tens of MB.
- [ ] A fresh clone works and the venv can still be rebuilt from documented steps.

---

## T8 — Commit pending dependency changes and pin versions

**Priority: P2 (trivial, but currently the tree is dirty)**

### Current state
`requirements.txt` has **uncommitted** additions: `matplotlib`, `requests`,
`python-docx`, `python-pptx`, `lxml` — all genuinely required by
`src/ablation.py`, `scripts/tripo3d_generate.py` and the document-generation
scripts. Everything is specified as `>=` lower bounds, with no lockfile.

### Steps
1. Commit the pending change (it is correct — these imports are real).
2. Record exact working versions (`pip freeze` into a
   `requirements.lock.txt`), keeping `requirements.txt` as the readable list.
   For a dissertation, the examiner reproducing your numbers matters more than
   dependency flexibility.
3. Keep and prominently comment the existing `llama-cpp-python` pin — wheels
   0.3.24+ are AVX512-built and crash on this AVX2-only CPU. This is exactly the
   class of failure a lockfile prevents.

### Acceptance criteria
- [ ] Working tree clean.
- [ ] A documented, tested install path from a fresh venv.

---

## T9 — Decide: run the GSO benchmark, or formally drop it

**Priority: P2 — but decide early, because it changes what Chapter 6 claims**

### Why it matters
This is the one gap where **the project's own plan and its actual results
disagree, silently.** `Proposal_Gap_Analysis_and_3Day_Plan.md` §4 Day 1 calls the
GSO mini-benchmark "the headline table of the thesis" and treats it as the
primary evidence for Objective 4. `Final_Evaluation.md` **never mentions GSO or
Objaverse at all** — ModelNet10 was substituted without the substitution being
recorded anywhere in the results document.

Either outcome is defensible. Leaving the two documents disagreeing is not.

### The two options

**Option A — run it (~6 h).** Download 10–15 Google Scanned Objects, render a
photo per object, generate with Shap-E, refine, and compute Chamfer/HD95 to the
real GT mesh. This is strictly stronger evidence than Experiment A, because the
ground truth is a *real scanned object* rather than a solidified CAD model —
which also removes the "method-family overlap" caveat currently recorded at
[Final_Evaluation.md §2.4](reports/Final_Evaluation.md), where the GT solid and
the voxel repair share the marching-cubes family *by construction*. That caveat
is the single most attackable point in the current evaluation.

**Option B — drop it formally (~0 h + writing).** Keep ModelNet10 and record the
substitution explicitly in the deviations table with the real justification
(ModelNet10 solidifies cleanly into watertight targets; GSO/Objaverse meshes are
more open and thin-shelled and resist clean solidification). Also carry the §2.4
caveats into the thesis rather than leaving them only in the report.

### Recommendation
**Option A if there is any time at all**, because it independently addresses the
strongest existing threat to validity rather than just documenting it. Fall back
to B otherwise — but make the choice deliberately and update *both* documents.

### Acceptance criteria
- [ ] `Final_Evaluation.md` and `Proposal_Gap_Analysis_and_3Day_Plan.md` agree
      on which dataset was used and why.
- [ ] If Option A: results reported for **all** attempted objects, including
      failures — not just the objects that worked.

---

## Notes

- **Verify before trusting any file/line reference above.** These were accurate
  when written; if the code has moved, re-locate rather than assuming.
- Run everything through the project `.venv` — never a bare `python`/`pip`
  (a system-Python invocation previously broke CLIP/SDS silently).
- Re-run the test suite after T1 and T3, both of which touch shared code paths
  used by the server, the ablation, and the benchmark — **but see T6 first**:
  until that lands, a passing test run is not evidence that anything still works.
- T1 and T3 change numbers that already appear in `Final_Evaluation.md`. Any
  affected table must be regenerated, not hand-edited.
- **Not included here, deliberately:** text-prompt input (no text path exists —
  `scripts/shape_e_generate.py` is image-only; declared out of scope in the
  3-day plan and defensible as such) and all thesis-wording items from sections
  A and B of the review.
