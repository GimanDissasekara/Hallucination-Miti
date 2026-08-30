# AGD — Completion Plan

The execution plan for finishing the project: what to do, in what order, why
that order, and what to do when something goes wrong.

## How the three documents relate

| Document | Answers | Read when |
|---|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | *How does the system work?* | Understanding or explaining the design |
| [Implementation_Tasks.md](Implementation_Tasks.md) | *What exactly must change, and where?* | Doing a specific task |
| **PLAN.md** (this) | *In what order, and what happens if it slips?* | Deciding what to work on next |

This file deliberately does **not** repeat task detail. It carries sequencing,
dependencies, decision points, and risk.

---

## 1. The plan in one paragraph

The system is built and working; what remains is **hardening and evidence**, not
architecture. So the plan front-loads a regression safety net (because none
currently exists), then fixes the one reproducible correctness bug, then closes
the weakest evidence gap, and only afterwards touches the components whose
behaviour is already acceptable. Every phase ends in a **coherent, submittable
state** — so if time runs out at any gate, what exists is consistent rather than
half-migrated.

---

## 2. Design principles behind the ordering

These are the rules I used to sequence the work. If you disagree with a
sequencing choice, this is the section to argue with.

1. **Safety net before edits.** T6 comes first because six of the remaining
   tasks have acceptance criteria of the form "existing behaviour does not
   regress," and there is currently nothing that can detect a regression. Doing
   T6 last would mean every earlier task was verified by hand and by hope.
2. **Cheap correctness before expensive improvement.** A two-hour fix that
   removes a demo-day hang outranks a six-hour improvement to a component that
   already works.
3. **Fix measurement before changing what is measured.** T3 (guard) precedes T4
   (critic) because retraining the critic changes *where* the loop edits, and
   the guard must be trustworthy before that shift happens. Doing it the other
   way round means a guard bug and a critic change land together and cannot be
   attributed.
4. **Reversible before irreversible.** T7 rewrites git history. It happens after
   pending work is committed and a backup is taken, never before.
5. **Decide early, execute late.** T9 is a choice about what the thesis claims.
   Make the decision in Phase 0; the work can land in Phase 4.
6. **Every phase ends submittable.** No phase leaves the repo in a state where
   the code and the reports disagree.

---

## 3. Dependency graph

```mermaid
graph TB
    T6["T6 · Test suite<br/>~4 h"]
    T8["T8 · Commit deps<br/>~30 m"]
    T7["T7 · Purge 2.4 GB wheel<br/>~1 h"]
    T1["T1 · Cotangent clamp<br/>~2 h"]
    T2["T2 · Naive baseline row<br/>~3 h"]
    T3["T3 · Silhouette guard<br/>~5 h"]
    T4["T4 · Critic on GT labels<br/>~6 h"]
    T5["T5 · Generator coverage<br/>~4 h"]
    T9["T9 · GSO decision<br/>0 or ~6 h"]
    T8 --> T7
    T6 -->|"regression net"| T1
    T6 -->|"regression net"| T3
    T6 -->|"asserts weight invariant"| T2
    T2 -->|"row must exist<br/>before re-run"| T4
    T3 -->|"guard must be correct<br/>before critic shifts edits"| T4
    T6 --> T5
    T9 -.->|"decide in Phase 0,<br/>execute in Phase 4"| T5
    style T6 fill:#1f6feb,color:#fff
    style T1 fill:#1f6feb,color:#fff
    style T2 fill:#1f6feb,color:#fff
```

**Hard dependencies** (violating these causes rework): `T8 → T7`, `T2 → T4`,
`T3 → T4`.
**Soft dependencies** (violating these costs confidence, not rework): everything
gated on T6.

---

## 4. Phases

Total: **~25.5 h** (T9 Option B) or **~31.5 h** (T9 Option A) — roughly 3–4
working days. Effort figures are from
[Implementation_Tasks.md](Implementation_Tasks.md) and are estimates, not
commitments.

### Phase 0 — Make the repo safe to work in · ~5.5 h
**T8 → T7 → T6**

Nothing here improves the research. It makes everything after it verifiable and
reversible, which is why it is first.

- **T8** (~30 m) — commit the pending `requirements.txt` changes and add a
  lockfile. Do this first so T7's history rewrite doesn't strand uncommitted work.
- **T7** (~1 h) — back up the repo, then purge the 2.4 GB torch wheel from git
  history. ⚠️ Irreversible without the backup. Move the wheel outside the repo;
  do not delete it — the venv still needs it.
- **T6** (~4 h) — real assertions plus coverage of loop, repair, guard, critic,
  and grounding.

**Gate — do not proceed until all are true:**
- [ ] `pytest tests/` fails when a deliberate bug is introduced (verify this on a
      scratch branch — an untested test suite is the same problem one level up)
- [ ] Fresh clone works; venv rebuildable from documented steps
- [ ] `git count-objects -vH` shows a pack in the low tens of MB
- [ ] **T9 decided** (Option A or B) and written down — the decision, not the work

---

### Phase 1 — Correctness and the evidence floor · ~5 h
**T1 ∥ T2** (independent — either order, or interleaved)

- **T1** (~2 h) — reproduce the cotangent hang on
  `src/ablation_input/gen_e29fa5cedab8.obj`, profile it, **then** clamp. Do not
  clamp first and declare victory: confirm the mechanism, because the sliver
  hypothesis is a hypothesis.
- **T2** (~3 h) — add the `naive_laplacian` condition (uniform Laplacian, no
  critic weighting, no topology repair) and re-run the ablation.

This is the highest value-per-hour phase in the plan. T1 removes the only known
unexplained failure mode; T2 gives Objective 4 the running baseline it currently
lacks.

**Gate:**
- [ ] `cot_laplacian` completes on the problem mesh in normal wall-clock time
- [ ] Cotangent output on healthy meshes is **numerically unchanged** (verify
      against a stored baseline — the clamp must not silently alter results)
- [ ] `naive_laplacian` row exists, and its topology columns are unchanged from
      input (if topology *did* change, stop and investigate — something is leaking)
- [ ] `Final_Evaluation.md` §3.2 caveat updated from "issue to fix" to root cause

---

### Phase 2 — Fix the guard · ~5 h
**T3**

Switch the geometry-preservation guard from total surface area to
silhouette/visible area, keeping total area as a secondary signal so the guard
disqualifies on *either*.

Two things make this the most delicate task in the plan, and both are easy to
underestimate:

1. **Baseline ordering.** The guard baseline is established before the first
   render ([loop.py:465](../src/refinement/loop.py#L465)), but silhouette masks
   only exist after rendering. Pick seed-render or deferred-activation, and
   document why.
2. **Thresholds do not transfer.** `max_geometry_loss=0.12` and
   `max_geometry_growth=0.15` were tuned against total area. Re-tune against the
   ablation set and record the new values with evidence.

**Gate:**
- [ ] Interior-shell deletion: silhouette guard **passes** it, total-area guard
      would have blocked it (this regression is the entire justification for T3)
- [ ] Real-part deletion (petal case): still **blocked**
- [ ] No previously-improving condition now returns the unedited input
- [ ] Affected tables in `Final_Evaluation.md` **regenerated**, not hand-edited

---

### Phase 3 — Upgrade the critic · ~6 h
**T4** — requires T2 and T3 complete

Emit per-vertex labels from the existing synthetic corruptions, retrain the GNN
against them (BCE, not MSE), report average precision and ROC-AUC instead of
Pearson r, and compare three critics: heuristic, distilled GNN, GT-trained GNN.

**Gate:**
- [ ] Labels eyeballed on at least one mesh per corruption type **before** any
      training run — a mislabelled corpus produces a confidently wrong critic
- [ ] Three-way comparison on held-out meshes
- [ ] Old checkpoint preserved; reports state which checkpoint produced which result
- [ ] **If the GT-trained critic loses, that is reported.** A negative result here
      is publishable and honest; quietly keeping the better number is not

---

### Phase 4 — Coverage and dataset · ~4 h, or ~10 h with T9 Option A
**T5 → T9 execution**

- **T5** — A/B volumetric repair on real Tripo3D outputs, then add a `--mesh-dir`
  mode to the GT benchmark reporting **topology only** (no GT exists for
  generator outputs; reporting distance-to-input as accuracy is the exact trap
  `Final_Evaluation.md` §1 warns about).
- **T9** — execute whichever option was decided in Phase 0.

**Gate:**
- [ ] Shipped Tripo3D default matches what the A/B actually showed
- [ ] `Final_Evaluation.md` and `Proposal_Gap_Analysis_and_3Day_Plan.md` agree on
      the dataset and the reason

---

## 5. Decision points

Three choices are yours, not mine. Two should be made in Phase 0.

### D1 — GSO benchmark: run it, or formally drop it? *(decide Phase 0)*

| | Option A — run GSO | Option B — keep ModelNet10 |
|---|---|---|
| Cost | ~6 h + download on a flaky connection | ~0 h + a paragraph |
| Payoff | **Removes** the method-family-overlap caveat (`Final_Evaluation.md` §2.4), where GT solid and voxel repair share the marching-cubes family *by construction* | Caveat stands, documented honestly |
| Risk | Download/generation time overruns | Examiner asks why the promised dataset changed |

**My recommendation: A if there is any slack at all**, because it independently
removes the strongest existing threat to validity rather than merely documenting
it. That caveat is the most attackable point in the current evaluation. Fall
back to B if the download stalls — but timebox it and decide, rather than
drifting.

### D2 — Tripo3D volumetric repair default *(decide in Phase 4, from data)*

Currently **off**, with a written rationale: Tripo3D meshes are already clean and
would only lose detail to voxelisation. Do not flip it on speculatively — run the
A/B and let the numbers decide. Either outcome is a result: if the exclusion
holds, it becomes a *measured* decision rather than an assumption.

### D3 — Git history rewrite *(decide Phase 0)*

T7's full fix requires `git filter-repo` + force-push. If anyone else holds a
clone, this invalidates it. If you would rather not rewrite history, the fallback
is `git rm --cached` + `.gitignore`, which stops the bleeding but **leaves the
2.4 GB in history** — a 2.81 GiB clone. Acceptable only if nobody needs to clone it.

---

## 6. Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| History rewrite destroys work | Low | **Severe** | Filesystem backup taken and verified *before* T7; T8 commits pending work first |
| T3 threshold re-tuning invalidates published numbers | **High** | Medium | Expected, not a surprise — Phase 2's gate requires regenerating tables rather than editing them |
| T1 clamp silently changes healthy-mesh results | Medium | High | Gate requires numerically-unchanged output on a stored healthy-mesh baseline |
| T4 produces a worse critic | Medium | Low | Old checkpoint preserved; negative result is reportable and the plan says so up front |
| GSO download stalls (flaky connection) | **High** | Low | Timeboxed; Option B is a complete fallback, pre-decided in Phase 0 |
| Synthetic labels don't transfer to real hallucinations | High | Medium | Domain gap stated explicitly in the write-up; Experiment B on real meshes remains the counterweight |
| Time runs out mid-plan | Medium | Low | **Phase gates are designed so stopping at any gate leaves a coherent state** |

The last row is the load-bearing one. If you stop after Phase 1, the project is
strictly better than today and internally consistent. The same is true after
Phase 2 and after Phase 3. There is no phase whose partial completion leaves the
repo worse than not having started.

---

## 7. Definition of done

**Per task** — the acceptance criteria in
[Implementation_Tasks.md](Implementation_Tasks.md).

**Overall:**
- [ ] `pytest tests/` green, and demonstrably capable of failing
- [ ] No known reproducible hang
- [ ] Every number in `Final_Evaluation.md` regenerated by a command recorded in
      §5 of that document
- [ ] Code, task file, architecture doc, and evaluation report agree with each other
- [ ] Fresh clone → documented setup → tests pass → demo runs
- [ ] Every deviation from the proposal recorded **with its justification**, in
      one place

---

## 8. Scope boundaries

**Explicitly out of scope**, each for a stated reason:

| Excluded | Why |
|---|---|
| Thesis wording / terminology fixes | Excluded at your instruction. **Not dropped** — sections A and B of your review still hold, including the "adversarial" terminology paragraph, which is the single highest-risk phrase in the document because it is in the title |
| Text-prompt input path | No text path exists (`shape_e_generate.py` is image-only); declared out of scope in the 3-day plan and defensible — the proposal's own architecture section accepts "text/single-image" |
| Reproducing Hallo3D as running code | Out of scope; T2's naive baseline is the cheap, honest stand-in |
| Full Objaverse benchmarking | Multi-TB; a curated subset is stronger per-object evidence anyway |
| Threestudio integration | Needs ≥12 GB VRAM; the hardware constraint is documented and drives the whole design |
| Retraining on **human**-annotated data | Acknowledged future work; T4's synthetic labels are the achievable version |

---

## 9. Working notes

- **Always the project venvs** — never a bare `python`/`pip`. A system-Python
  invocation previously broke CLIP/SDS *silently*, which is the worst kind of
  breakage: everything appears to run.
- **Commit at every phase gate**, not just at the end.
- **Regenerate, don't hand-edit** any table in `Final_Evaluation.md`. Hand-edited
  numbers are unreproducible numbers, and §5 of that document promises they can
  be reproduced.
- When a task lands, update **both** the task file and
  [ARCHITECTURE.md](ARCHITECTURE.md) §10. Letting them drift apart is exactly the
  failure T9 exists to correct.

---

## 10. About this plan

I wrote it from a direct audit of the repository: the five items in your review's
section C, plus four more (T6–T9) that the audit surfaced and neither of us had
listed. The judgment calls worth knowing about:

- **I put the test suite first**, ahead of research work. That is a real cost —
  four hours that produce no new results. I recommend it anyway because
  `tests/smoke_test.py` currently prints "All tests passed" unconditionally and
  covers none of the modules the other tasks touch, which made the acceptance
  criteria in my own first draft close to meaningless.
- **I did not treat your review as a specification.** T5 in particular is
  largely already implemented, and one part of what it asked for — enabling
  volumetric repair for Tripo3D — is contradicted by a deliberate, documented
  design decision. I rewrote it as *measure first, then decide*.
- **I flagged T9 as a contradiction rather than a writing task.** Your item B3
  framed the ModelNet10 substitution as something to document. The audit found
  that your own gap-analysis calls the GSO benchmark "the headline table of the
  thesis" while `Final_Evaluation.md` never mentions GSO at all. That is two
  project documents disagreeing, which is a different problem from an undocumented
  choice.
- **Estimates are estimates.** They assume familiarity with the code (yours) and
  no environment surprises. T3 and T4 are the two most likely to overrun — T3
  because of the baseline-ordering problem, T4 because label correctness is
  fiddly and must be verified before training rather than after.
