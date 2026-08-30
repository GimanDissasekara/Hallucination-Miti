# AGD — Baseline Comparison Plan

What to add so that Objective 4's *"quantitative and qualitative evaluation
against baseline models"* is backed by baselines that were **actually run**,
not described.

| Document | Answers | Read when |
|---|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | *How does the system work?* | Understanding the design |
| [Implementation_Tasks.md](Implementation_Tasks.md) | *What must change, and where?* | Doing a task |
| [PLAN.md](PLAN.md) | *In what order?* | Deciding what's next |
| **BASELINE_PLAN.md** (this) | *What are we comparing against, and is that comparison fair?* | Building the evaluation table |

---

## 1. The gap in one paragraph

Everything currently reported in [Final_Evaluation.md](reports/Final_Evaluation.md)
is **AGD compared to AGD**. Experiment A contrasts the project's own surface
repair against the project's own voxel repair. Experiment B is a cumulative
ablation over the project's own components. The literature comparison is a
table of *published numbers from papers that were never run*. To date, **zero
lines of third-party code have been executed against this pipeline.** T2's
`naive_laplacian` row helps, but it is still AGD's own optimiser with its
weighting switched off — an ablation, not a baseline. Objective 4 says
*baseline models*, and an ablation is not a model.

### The three questions this plan exists to answer

None of them is answerable from the current evaluation, and all three are
obvious first questions in a viva:

1. **"Why not just run MeshFix?"** — a 2010 method, one `pip install`, roughly a
   second per mesh, that also outputs a single watertight manifold. If AGD does
   not beat it, that must be known before the examiner discovers it.
2. **"Is your voxel repair better than plain voxelisation?"** — §2.3's headline
   is *voxel beats surface*. That result is equally consistent with
   *voxelisation beats surface, and AGD's morphological close, silhouette carve
   and area-ratio guard contribute nothing.* The experiment that separates
   those two readings has not been run. **This is the highest-risk unanswered
   question in the evaluation**, because it targets the headline claim directly.
3. **"Is your learned critic better than curvature?"** — the GNN is currently
   validated at Pearson r ≈ 0.94 *against the heuristic it was distilled from*.
   T4 fixes the training signal, but the comparison set stays entirely in-house.

---

## 2. Design principles

1. **Same input, same metrics, same harness.** A baseline that runs on
   different meshes or reports different numbers is not a comparison. Every
   baseline consumes the identical corrupted mesh Experiment A already produces
   and is scored by the identical `geometry_metrics` call.
2. **Baselines run raw, as their authors intended.** Do not wrap a third-party
   method in AGD's geometry-preservation guard and then report the result as
   that method's performance. The guard is *AGD's contribution* — it is isolated
   in its own row (§4.3), not smuggled into the competition.
3. **A method-family competitor beats a same-family one.** Poisson
   reconstruction is worth more than another marching-cubes variant, because it
   is the only cheap way to attack the §2.4 method-overlap caveat (§6).
4. **Failures are results.** If MeshFix crashes on 3 of 20 meshes, that is
   reported as 3 crashes — not as 17 successes with a silently reduced N.
   Robustness is a legitimate axis and AGD's self-rejection behaviour (§2.4 of
   the evaluation) only means something if the baselines' failure rates are on
   the same page.
5. **Cost is part of the comparison.** AGD takes minutes; MeshFix takes a
   second. Reporting that up front is far stronger than being asked.
6. **Isolate the environment.** Baselines get their **own venv**
   (`.venv-baselines`). `open3d` pins numpy aggressively and the root `.venv`
   carries a working CUDA torch + diffusers stack for CLIP/SDS. A dependency
   resolution that silently downgrades numpy in the root venv would break
   guidance in exactly the invisible way that has bitten this project before.

---

## 3. Baseline taxonomy

```mermaid
graph TB
    subgraph T0["Tier 0 — Reference anchors (free)"]
        A1["identity"]
        A2["largest_cc"]
        A3["convex_hull"]
    end
    subgraph T1["Tier 1 — Classical smoothing (no new deps)"]
        B1["laplacian_uniform (T2)"]
        B2["taubin"]
    end
    subgraph T2X["Tier 2 — Published repair / reconstruction"]
        C1["meshfix — Attene 2010"]
        C2["poisson — Kazhdan &amp; Hoppe 2013"]
        C3["voxel_plain — AGD minus its additions"]
    end
    subgraph T3["Tier 3 — Detection baselines (critic)"]
        D1["random · curvature_only · component_size_only"]
        D2["vlm_llava — LMM-guidance family"]
    end
    T0 --> OURS["AGD: agd_surface · agd_voxel"]
    T1 --> OURS
    T2X --> OURS
    T3 --> CRIT["Critic comparison"]
    style C1 fill:#1f6feb,color:#fff
    style C3 fill:#1f6feb,color:#fff
```

Blue = the two rows that carry the most defensive value per hour spent.

---

## 4. The baseline matrix

### 4.1 Correction baselines — run inside Experiment A

Each is applied to the **corrupted mesh**, then scored against the ground-truth
solid using the metrics already in `geometry_metrics.py` (CD, HD95, NCS,
angular error, components, |genus|, watertight).

| id | Method | Source | Family | The question it answers | Effort |
|---|---|---|---|---|---|
| `identity` | none | — | — | Floor. Already the `corrupted` column. | 0 |
| `largest_cc` | keep the largest connected component | `trimesh.split()` | trivial | How much of AGD's floater win is available for one line of code? | ~1 h |
| `convex_hull` | `mesh.convex_hull` | `trimesh` | degenerate | Demonstrates that **watertight ↑ is gameable** — 100% watertight, geometrically absurd. Guards the reader against over-reading §2.3's watertight row. | ~0.5 h |
| `laplacian_uniform` | uniform Laplacian, no weighting, no repair | own (**T2**) | smoothing | What does the machinery buy over naive smoothing? | T2 |
| `taubin` | λ\|μ shrink-free smoothing (Taubin 1995) | own `TaubinOptimizer` (**already implemented**) | smoothing | The *standard* smoothing baseline. Uniform Laplacian shrinks, so beating it is a weak claim; beating Taubin is the real one. | ~1 h |
| `meshfix` | MeshFix (Attene 2010) | `pymeshfix` | published repair | **The** canonical automatic repair baseline. Same output contract as AGD: one watertight manifold. | ~2.5 h |
| `poisson` | Screened Poisson reconstruction (Kazhdan & Hoppe 2013) | `open3d` | published reconstruction | A volumetric competitor from a **different method family** than marching cubes — see §6. | ~3 h |
| `voxel_plain` | voxelise → marching cubes, **no** morphological close, **no** silhouette carve, **no** area-ratio guard | own, ablated | AGD-minus | **Isolates AGD's actual volumetric contribution.** Question 2 of §1. | ~1.5 h |
| `agd_surface` | AGD, surface repair | ours | — | existing | 0 |
| `agd_voxel` | AGD, full | ours | — | existing | 0 |
| `agd_voxel_noguard` | AGD with the geometry-preservation guard disabled | ours | — | Quantifies what the guard buys, rather than asserting it. Expected to be *worse* — that is the point. | ~1 h |

### 4.2 Detection baselines — folds into T4

The critic currently has no comparator that is not its own ancestor. Once T4
emits per-vertex ground-truth labels, these cost almost nothing because the
label set and the AP/ROC-AUC harness already have to exist.

| id | Scorer | Answers |
|---|---|---|
| `random` | uniform random per vertex | Chance floor. Without it, an AP of 0.4 is uninterpretable. |
| `curvature_only` | critic feature 3 alone | Is the 4-feature blend earning its keep over one classical geometric signal? |
| `component_size_only` | critic feature 4 alone | How much of the critic's AP is just "small component = bad"? If most of it, the GNN's contribution is much narrower than claimed. |
| `heuristic` | `HeuristicCritic` | In-house floor (exists) |
| `gnn_distilled` | current checkpoint | Existing result |
| `gnn_gt` | T4's retrained critic | The claim |
| `vlm_llava` | LLaVA per-view severity, projected to vertices via existing grounding | The **LMM-guidance family** — the closest honest stand-in for Hallo3D. |

### 4.3 What is deliberately *not* a baseline

| Excluded | Why |
|---|---|
| Hallo3D itself | No runnable public implementation; needs a frontier VLM. `vlm_llava` is the stand-in and **must be labelled as an approximation of the LMM-guidance principle, not as Hallo3D**. Claiming otherwise is the single easiest way to lose credibility in the viva. |
| Learning-based mesh completion (e.g. point-completion / implicit-completion networks) | Requires training data and compute this project does not have. Named in related work, not run. |
| Threestudio / other generators as correction baselines | They generate, they do not correct. Generator comparison is T5's axis, not this document's. |
| Commercial mesh repair (Netfabb, Meshmixer) | GUI-only; not scriptable into a reproducible harness. |

---

## 5. Implementation

### 5.1 A uniform baseline interface

Follow the repo's existing protocol convention (`ViewDetector`,
`MeshOptimizer`, `Critic` — [ARCHITECTURE.md §6](ARCHITECTURE.md)) so baselines
are a list, not a branch:

```python
# src/baselines.py  (new)
class MeshBaseline(Protocol):
    name: str
    available: bool                    # False when the optional dep is missing
    def apply(self, mesh: trimesh.Trimesh,
              photo: Optional[Path] = None) -> BaselineResult: ...

@dataclass
class BaselineResult:
    mesh: Optional[trimesh.Trimesh]    # None on failure
    elapsed_s: float
    failed: bool = False
    failure_reason: str = ""           # recorded, never silently dropped
```

`failed` is load-bearing. Third-party repair code raises, hangs, and returns
empty meshes on adversarial input; a harness that treats those as "skip" will
quietly inflate every baseline's score.

Wire in via `--baselines` on
[gt_recovery_benchmark.py](../scripts/gt_recovery_benchmark.py) so the existing
corruption, normalisation and metric path is reused verbatim. Add the same flag
to [ablation.py](../src/ablation.py) for the real-mesh (topology-only) version.

### 5.2 Environment

```
.venv-baselines/          # new, isolated
    pymeshfix
    open3d
    trimesh, numpy, scipy  # matching the root venv's major versions
```

Baselines run as a **subprocess** writing meshes to disk, exactly as generation
already does under `GEN_LOCK`. Metrics are then computed in the root venv, so
**every number in the table comes from one implementation of the metrics** —
which is the only way the comparison is meaningful.

Both packages have cp310 Windows wheels; the venv is Python 3.10.11, so no
compiler is needed. Verify before committing to the plan:

```
py -3.10 -m venv .venv-baselines
.venv-baselines\Scripts\pip.exe install pymeshfix open3d trimesh
```

### 5.3 Parameter choices that must be recorded, not tuned to taste

Two baselines have a knob that materially changes the outcome. Choosing them
badly makes the comparison unfair in AGD's favour, which is worse than losing
honestly.

| Baseline | Knob | Rule |
|---|---|---|
| `poisson` | reconstruction depth, and the **density quantile** used to trim the inflated hull | Sweep depth ∈ {8, 9, 10} and quantile ∈ {0.01, 0.05, 0.1} on a held-out mesh, pick by **the baseline's own best Chamfer-to-GT**, then freeze. Report the sweep. |
| `voxel_plain` | grid resolution | **Identical to `agd_voxel`** (160). Any other value makes the ablation meaningless. |
| `taubin` / `laplacian_uniform` | iteration count | Match AGD's inner-iteration budget, or sweep and take each baseline's best. Do not use AGD's count if it is bad for them. |

Give every baseline its best shot. A baseline hobbled by a lazy parameter
choice produces a win that evaporates the moment anyone re-runs it.

### 5.4 Statistical protocol

The current evaluation runs **one** Wilcoxon test at N = 10. This plan adds
roughly eight comparisons, at which point uncorrected p-values are not
defensible.

- **Raise N to ≥ 20 meshes.** Experiment A needs no GPU and runs in 10–20
  minutes; N = 10 was a convenience, not a constraint. At N = 10 the smallest
  attainable Wilcoxon p is ≈ 0.002, so after correcting for eight comparisons
  almost nothing can reach significance *regardless of how good the method is*.
  This single change is the cheapest improvement in the plan.
- **Paired Wilcoxon signed-rank, AGD vs each baseline**, on Chamfer-to-GT and
  separately on HD95.
- **Holm–Bonferroni** across the baseline family. Report raw and adjusted p.
- **Rank-biserial effect size** for every comparison, as §2.3 already does.
- **Report the coverage rate** (meshes each baseline completed) beside every
  aggregate. A mean over a different subset is a different number.

### 5.5 The results table to produce

One table replacing/extending §2.3, sorted by Chamfer:

| Method | Family | CD ↓ | HD95 ↓ | NCS ↑ | comp ↓ | \|genus\| ↓ | watertight | completed | s/mesh | p vs AGD (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|

`s/mesh` and `completed` are not decoration — they are the columns that make the
table read as an engineering evaluation rather than a scoreboard.

---

## 6. How this changes decision D1 (the GSO question)

[PLAN.md §5](PLAN.md) frames D1 as: spend ~6 h downloading GSO to remove the
§2.4 **method-family-overlap** caveat — that the GT solid and AGD's voxel repair
both come from the marching-cubes family, so part of the CD advantage is true by
construction.

**Adding `poisson` attacks that caveat more directly, for less.** A different
dataset does not change the fact that GT and repair share a method family;
solidified GT is still marching cubes whatever mesh it came from. A
**different-family competitor scored on the same GT** does address it: if AGD
beats Poisson on the same targets, the shared-family advantage is bounded by
that margin rather than left as an open concession.

This does not make GSO worthless — it independently tests dataset
generalisation, which nothing here does. But it does mean **D1 Option B (keep
ModelNet10) becomes considerably more defensible** once `poisson` is in the
table. If time is short, spend it here rather than on the download.

---

## 7. Sequencing and effort

Total **~14.5 h** for the correction baselines, **~3 h** more for detection
(largely absorbed by T4).

| Stage | Contents | Effort | Ends in a submittable state? |
|---|---|---|---|
| **B0** | `.venv-baselines`, `src/baselines.py`, `--baselines` flag, `identity` + `largest_cc` + `convex_hull` | ~3 h | Yes — three anchor rows |
| **B1** | `taubin`, plus T2's `laplacian_uniform` | ~1 h | Yes — smoothing floor established |
| **B2** | `voxel_plain` and `agd_voxel_noguard` | ~2.5 h | **Yes, and this is the critical one** — answers §1 question 2 |
| **B3** | `meshfix` | ~2.5 h | Yes — first third-party method in the table |
| **B4** | `poisson` + parameter sweep | ~3 h | Yes — cross-family comparison; unlocks §6 |
| **B5** | N → 20, Holm correction, coverage + runtime columns, regenerate §2.3 | ~2.5 h | Yes — the deliverable table |
| **B6** | Detection baselines (§4.2) | ~3 h | Folds into T4 |

**Dependencies:** B0 gates everything. B2 needs nothing external and should not
wait on B3/B4 — if only one stage gets done, it is B2. B5 should run last so the
table is regenerated once. B6 requires T4's labels.

**Where it slots into [PLAN.md](PLAN.md):** B0–B2 belong with Phase 1, next to
T2 — same objective, same harness, and T2 is already half of B1. B3–B5 form a
new phase after Phase 2 (the guard change in T3 alters `agd_*` rows, so
regenerating the table before T3 lands means regenerating it twice). B6 rides
along with Phase 3.

### If there is only time for one thing

**`voxel_plain` (B2).** It costs ~1.5 h, needs no new dependency, and it is the
one experiment whose absence lets a reader dismiss the headline result as an
artefact of voxelisation. Everything else in this document strengthens the
evaluation; that one row protects it.

---

## 8. Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| **`voxel_plain` matches `agd_voxel`** — the additions contribute nothing measurable | **Medium** | **High** | Report it. The contribution then narrows to the *guard* and *gating*, which §2.4's graceful-degradation finding already supports with evidence. Discovering this in the viva instead is the bad outcome. |
| `open3d` downgrades numpy and breaks CLIP/SDS in the root venv | Medium | **High** | Separate `.venv-baselines`; baselines run as a subprocess. Non-negotiable. |
| MeshFix beats AGD on Chamfer | Medium | Medium | Plausible and survivable — MeshFix does not use the photo, does not target hallucinations semantically, and cannot remove an interior shell that is itself a valid closed manifold. Frame the contribution on the axes AGD actually claims, and report the loss. |
| MeshFix crashes on corrupted input | **High** | Low | Expected; that is why `failed` is in the interface. Coverage rate is a reported column. |
| Poisson's density-trim knob dominates the result | Medium | Medium | Sweep and freeze (§5.3), report the sweep alongside the chosen value. |
| N = 20 solidification yields fewer usable meshes than expected | Medium | Low | The §2.4 exclusion criterion is already documented; widen the class list before loosening the criterion. |
| Adding baselines invalidates published §2.3 numbers | Low | Low | §2.3 rows are unaffected — baselines are new columns/rows. Only T3 changes existing numbers. |
| MeshFix licence terms | — | Low | MeshFix is free for research use with restrictions on commercial use. **Check and record the terms before vendoring**; academic thesis use is the intended case, but state it rather than assume it. |

---

## 9. Definition of done

- [ ] `.venv-baselines` reproducible from a documented command; root `.venv`
      provably untouched (`pip freeze` diff before/after is empty)
- [ ] Every baseline in §4.1 either produces a row or is recorded as unavailable
      with a reason — no silent omissions
- [ ] Every metric in the table computed by **one** implementation, in the root
      venv, from meshes on disk
- [ ] Coverage rate and seconds-per-mesh reported for every method
- [ ] N ≥ 20; Holm-adjusted p-values and effect sizes reported for every
      AGD-vs-baseline comparison
- [ ] §2.3 and §6 of [Final_Evaluation.md](reports/Final_Evaluation.md)
      **regenerated by a recorded command**, not hand-edited
- [ ] `vlm_llava` labelled as an approximation of the LMM-guidance family,
      never as Hallo3D
- [ ] Any baseline that beats AGD on any metric appears in the report **with
      that result stated in the text**, not only in the table

---

## 10. Judgement calls in this plan

- **I ranked `voxel_plain` above `meshfix`**, even though MeshFix is the more
  obvious "baseline comparison" and looks better on a slide. `voxel_plain` tests
  the specific claim the thesis actually makes; MeshFix tests whether the
  problem needed a new method at all. Both matter, but only one of them can
  invalidate §2.3's headline, and it is the cheap one.
- **I recommend raising N before adding more methods.** Eight comparisons at
  N = 10 produce a table where nothing is significant and the honest conclusion
  is "underpowered." More baselines at insufficient N is a worse table, not a
  better one.
- **I did not propose reimplementing Hallo3D**, in line with
  [PLAN.md §8](PLAN.md). But I moved the existing LLaVA study from a side report
  into the baseline matrix, because the proposal frames the entire research gap
  against LMM-guided detection — leaving that comparison outside the results
  table understates work that has already been done.
- **I assumed the guard stays out of the baselines.** If you would rather report
  "every method plus AGD's guard," that is a defensible alternative framing, but
  it must be *stated*, and `agd_voxel_noguard` becomes mandatory rather than
  optional.
- **Effort estimates assume the wheels install cleanly.** `open3d` on Windows is
  the one with real installation risk; if B4 stalls past an hour, drop it and
  document D1 Option A (GSO) as the remaining answer to the §2.4 caveat.
