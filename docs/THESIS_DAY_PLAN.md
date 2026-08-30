# AGD — One-Day Evaluation Completion Plan

**Written 2026-07-30. Thesis due today.** This plan assumes writing and computing
happen in parallel: every experiment below runs unattended while chapters are
being written.

Companion documents: [PLAN.md](PLAN.md) (full ordering),
[BASELINE_PLAN.md](BASELINE_PLAN.md) (baseline matrix),
[Final_Evaluation.md](reports/Final_Evaluation.md) (results source of truth).

---

## 1. Headline: the premise "online generators have no hallucinations" is false

This was measured today on meshes already on disk — 68 raw generator outputs, no
new API calls, no credits spent.

| Generator | N | components (mean / median) | \|genus\| (mean / median / max) | watertight | \|genus\|>2 |
|---|---|---|---|---|---|
| Shap-E (local) | 54 | 5.67 / 2.0 | 11.26 / **4.5** / 127 | 53/54 (98%) | 33/54 (61%) |
| **Tripo3D (online)** | 8 | 2.00 / 1.5 | 8.75 / **7.5** / 19 | **5/8 (62%)** | **6/8 (75%)** |
| TripoSR (local) | 6 | 4.83 / 3.0 | 2.33 / 1.0 / 9 | 6/6 (100%) | 2/6 (33%) |

**Read the genus row carefully.** Tripo3D's *median* spurious-handle count is
**7.5 against Shap-E's 4.5**, and 75% of its meshes carry more than two spurious
tunnels versus 61% for Shap-E. It is also the **least** watertight of the three.

What Tripo3D genuinely fixes is **floaters**: mean floater mass ≈ 0% versus
Shap-E's 9.4%, and 2.0 components versus 5.67.

So the accurate statement is:

> Commercial generators have largely solved the **visible** hallucination class
> (floating blobs, disconnected debris) and have **not** solved the **invisible**
> class (spurious handles, tunnels, non-watertight boundaries). Because the
> remaining defects are hidden under a high-quality texture, they are invisible
> to exactly the inspection method — looking at it — that most users apply.

### Why this rescues the thesis instead of damaging it

The observation that prompted this — *"online models look perfect, so what am I
even fixing?"* — is itself the finding. A trained researcher looked at textured
commercial output and concluded it was defect-free; it carries a median of 7.5
spurious handles. That is direct evidence that **visual inspection is not a
sufficient quality measure for generated 3D geometry**, which is the premise the
entire project rests on.

**Old framing** (weak, and easy to attack): *3D generators produce broken meshes;
we detect and repair them.* → Examiner: "Commercial tools don't have this
problem, so the work is obsolete."

**New framing** (defensible, and backed by the table above): *Generated 3D assets
carry geometric defects that improving texture and visual quality does not remove
and actively conceals. We measured this across three generators and 68 meshes. AGD
is a geometric audit layer plus a guarded corrector that operates on the defect
class visual inspection cannot reach.*

State the limitation plainly: **N = 8 for Tripo3D.** The floater conclusion is
strong (0% vs 9.4% is not a marginal difference); the genus conclusion should be
stated as *"Tripo3D shows no advantage on genus in this sample"* rather than
*"Tripo3D is worse."* Do not over-claim on eight meshes.

---

## 2. A live bug found while measuring this — fix before anything else

`trimesh.load(path, force="mesh")` **does not merge vertices split along UV
seams.** On textured meshes it reports wildly wrong topology:

| Job | components as loaded | true components |
|---|---|---|
| `f38ecf628da2` | 256 | 5 |
| `5bd3c9b4a5d5` | 233 | 1 |
| `167e17f59341` | 43 | 1 |

Across all 8 Tripo3D meshes the pipeline sees **160 components on average where
the truth is 2.0**, and 96% "floater mass" where the truth is ~0%.

**Affected call sites** — all use the same unsafe pattern:

- [agd_pipeline.py:60](../src/agd_pipeline.py#L60)
- [discriminator.py:383](../src/discriminator.py#L383)
- [gnn_train.py:68](../src/gnn_train.py#L68)
- [refinement/cli.py:45](../src/refinement/cli.py#L45)
- [server/app.py:588](../server/app.py#L588)

**Consequences if not fixed:** the quality gate mis-scores every textured mesh
and would re-roll good ones; the critic's floater feature (feature 4) flags
essentially the whole mesh; the discriminator score is meaningless on any
textured input; and **every Tripo3D number in the thesis would be wrong.**

Shap-E output is untextured, which is why this never surfaced — the bug is
invisible on exactly the generator that was used for all published results, and
appears the moment a commercial generator is evaluated.

**The fix** — one helper, five call sites:

```python
# src/mesh_io.py (new)
def load_mesh(path) -> trimesh.Trimesh:
    """Load geometry only. UV-split vertices are welded by position.

    trimesh's default merge preserves UV seams, which reports a textured
    mesh as hundreds of disconnected components. Every topological metric
    in this project assumes position-connectivity, so visuals are dropped.
    """
    m = trimesh.load(path, force="mesh", process=False)
    bare = trimesh.Trimesh(vertices=np.asarray(m.vertices),
                           faces=np.asarray(m.faces),
                           process=True, validate=True)
    bare.merge_vertices()
    bare.remove_unreferenced_vertices()
    return bare
```

This is also a **methodology paragraph the thesis needs**: topological metrics
require position-welded input, and reporting them on UV-split meshes is a
silent, severe error. Any reader reproducing this work on textured assets hits
the same trap.

---

## 3. What is missing from the research

Ranked by *thesis risk*, not by effort.

| # | Missing | Risk | Status today |
|---|---|---|---|
| 1 | **No baseline was ever run as code** — Objective 4 says "comparison against baseline models"; every reported comparison is AGD vs AGD | **Critical** | [BASELINE_PLAN.md](BASELINE_PLAN.md); do `voxel_plain` only (§4 P4) |
| 2 | **`voxel_plain` untested** — the §2.3 headline "voxel beats surface" is equally explained by "voxelisation beats surface", crediting nothing to AGD | **Critical** | §4 P4 |
| 3 | **Generator comparison** — never run; the "is this problem still real?" question | **Critical** | **Data on disk; §4 P1** |
| 4 | **"Does no harm on clean input"** — the guard's central safety claim, never measured end-to-end | High | §4 P3 |
| 5 | **Ablation ran on near-clean meshes**, so every condition is flat and the method looks ineffective | High | §4 P2 |
| 6 | **Critic evaluation is circular** — GNN validated at r≈0.94 against the heuristic it was distilled from | High | T4; **cut today**, document as limitation |
| 7 | Only **one** qualitative case (the "8") | Medium | §4 P5 |
| 8 | Results reported as means only; no per-mesh table, no failure analysis | Medium | §4 P2 output |
| 9 | No runtime / cost column anywhere | Medium | Free — §4 P2 records it |
| 10 | No detector-level ablation (which detector earns its place) | Medium | Cut; future work |
| 11 | N=10 with one Wilcoxon → underpowered for any multi-method table | Medium | Raise N in §4 P2 |
| 12 | Test suite has no assertions (T6) | Low for thesis, **high for viva** | Cut; disclose if asked |

---

## 4. The one-day schedule

Ordered so that **compute runs in the background while chapters are written.**
Start P0–P2 first thing; they occupy the machine for hours.

### P0 · Fix the welding bug · ~30 min · **blocks everything**
Add `src/mesh_io.py` (§2), repoint the five call sites. Verify: the 8 Tripo3D
meshes report 1–5 components, not 43–256. Nothing else is trustworthy until this
lands.

### P1 · Generator comparison table · ~1 h · **highest value per hour**
Script `scripts/generator_survey.py` over `server/_jobs/*/input_*.obj`, grouped
by generator, emitting the §1 table as CSV + a bar chart. The numbers already
exist — this makes them reproducible by a recorded command.

→ **New thesis section: "Is the problem still real?"** Answers the single most
dangerous examiner question with data instead of an opinion.

### P2 · Re-run the ablation on the *defective* subset · ~2–3 h background
This is why the current before/after looks flat. `src/ablation_input/` holds 8
near-clean meshes — 1–2 components, genus 0–4 — so there is almost nothing to
repair, and the report says as much.

**There are 31 Shap-E meshes with >1 component and 33 with |genus|>2 sitting in
`server/_jobs/`.** Run on those.

Split the corpus by a **stated rule**, and report both halves:

| Subset | Rule | Expected result | What it demonstrates |
|---|---|---|---|
| `defective` | >1 component **or** \|genus\|>2 | Large before→after improvement | The method works where it is meant to |
| `clean` | neither | Output ≈ input, guard self-rejects | The method does no harm |

Reporting both is what separates a selection *rule* from cherry-picking. Stating
the rule in the thesis is mandatory — a filtered result with an undisclosed
filter is the finding an examiner will hunt for.

Record per-mesh rows and wall-clock seconds (gap #8, #9 — free here).

### P3 · "Does no harm" on clean input · ~1 h background
Run the full loop on the clean subset **and on the 8 Tripo3D meshes**. Report
the guard's self-rejection rate and the fraction of meshes returned unchanged.

→ **New thesis subsection: safety.** A correction system that damages good input
is unusable regardless of how well it repairs bad input. This claim is currently
asserted from the guard's design and never measured end to end. It is cheap, and
Tripo3D input makes it far more convincing than Shap-E input would.

### P4 · The one baseline that matters · ~1.5 h
`voxel_plain` from [BASELINE_PLAN.md](BASELINE_PLAN.md) §4.1 — marching cubes
only, no morphological close, no silhouette carve, no area guard, **identical
grid resolution (160)**. No new dependency; it is a flag through the existing
voxel path.

Without this row, §2.3's headline is attributable to voxelisation rather than to
this work. **If only one baseline is ever run, it is this one.**

### P5 · Qualitative figures · ~1 h
Three to five before/after renders from the P2 defective subset, chosen to cover
different defect classes (floater, tunnel, interior shell). Include **one failure
case** — the "8" precondition finding is already written and is the strongest
honest moment in the report. Reuse `scripts/generate_ch6_visuals.py`.

### Cut today — document as limitations, do not attempt
MeshFix and Poisson baselines · T4 critic retraining · T6 test assertions · GSO
download · T3 silhouette guard · T1 cotangent clamp.

Each gets one honest sentence in Limitations and Future Work. A stated known
limitation costs far less than a broken experiment finished at 3 a.m.

---

## 5. Chapters this produces

| Section | Source | New? |
|---|---|---|
| Motivation: "is the problem still real?" | P1 | **New** — and it is the strongest addition |
| Methodology: topological metrics need position-welded meshes | P0 / §2 | **New** |
| Results: defective-subset ablation, per-mesh + runtime | P2 | Replaces flat §3.2 |
| Results: safety — does no harm on clean input | P3 | **New** |
| Results: `voxel_plain` baseline | P4 | Closes Objective 4 partially |
| Qualitative gallery incl. one failure | P5 | Extends §4 |
| Limitations: no external baseline, circular critic, N=8 Tripo3D, no assertions | §3 | **New, and required** |

---

## 6. Two rules for today

**On making results look better.** The legitimate lever is *running on the
population the method targets* (P2) and *reporting the metrics that move*
(topology, not the discriminator score that the report already describes as
stubborn on near-clean meshes). Both require the selection rule to be stated in
the text. The illegitimate lever is choosing the subset after seeing which
subset wins. The difference is entirely whether the rule is written down
**before** the run and reported afterwards — so write it down first.

**On the Tripo3D numbers.** Eight meshes. The floater difference is large and
safe to claim. The genus difference is not — say "no advantage observed in this
sample," never "Tripo3D is worse than Shap-E." Over-claiming on N=8 in a viva
converts the best new result in this document into the weakest.
