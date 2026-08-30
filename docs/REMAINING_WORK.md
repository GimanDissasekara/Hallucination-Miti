# Remaining Work — Consolidated

Two questions answered here:

1. **§1–§2** — what coding remains, deduplicated from
   [PLAN.md](PLAN.md), [BASELINE_PLAN.md](BASELINE_PLAN.md),
   [THESIS_DAY_PLAN.md](THESIS_DAY_PLAN.md) and
   [LITERATURE_INTEGRATION.md](LITERATURE_INTEGRATION.md).
2. **§3** — is the image/VLM detection path strong enough? **Measured answer: no,
   and it is worse than "weak" — it is currently non-functional.**

---

## 1. Remaining code, ranked

Effort figures are estimates. "Blocks" means other work or published numbers are
wrong until it lands.

### Tier A — results are incorrect without these

| ID | Task | Effort | Why |
|---|---|---|---|
| **P0** | `src/mesh_io.py` position-welding loader; repoint 5 call sites | 30 m | **Blocks everything.** Tripo3D meshes currently read 160 components against a true 2.0. Every textured-mesh metric is wrong. |
| **P2a** | Mesh-selection script: split `server/_jobs/` into `defective` (>1 comp or \|genus\|>2) and `clean` | 1 h | The current ablation runs on 8 near-clean meshes, which is why every condition looks flat |
| **P2b** | Re-run ablation on both subsets; emit per-mesh rows + wall-clock | 2–3 h (mostly unattended) | Replaces the flat §3.2 table |
| **T2/B1** | `naive_laplacian` + `taubin` ablation rows (`repair`, `uniform_weights` fields on `AblationCondition`) | 3 h | Objective 4's baseline floor |
| **B2/P4** | `voxel_plain` — marching cubes only, no close/carve/guard, grid 160 | 1.5 h | **The single most important baseline.** Without it, §2.3's headline is attributable to voxelisation, not to your method |

### Tier B — fills a named evidence gap

| ID | Task | Effort | Why |
|---|---|---|---|
| **P1** | `scripts/generator_survey.py` — the Shap-E/Tripo3D/TripoSR defect table | 1 h | Makes the §1 THESIS_DAY_PLAN numbers reproducible by command |
| **P3** | "Does no harm" run: full loop on clean + Tripo3D meshes; report guard self-rejection rate | 1 h | The guard's central safety claim, never measured end-to-end |
| **L4** | Adversarial Yes-rate: VLM on 23 verified-clean meshes | 1.5 h | Quantifies the proposal's secondary-hallucination claim; see §3 |
| **T1** | Clamp cotangent weights; reproduce the hang on `gen_e29fa5cedab8.obj` first | 2 h | Only known reproducible hang |
| **B5** | Raise GT-recovery N from 10 → 20; Holm correction; coverage + runtime columns | 2.5 h | At N=10 with 8 comparisons nothing can reach significance |

### Tier C — real work, not thesis-blocking

| ID | Task | Effort |
|---|---|---|
| **T6** | Test suite with actual assertions (currently prints "All tests passed" unconditionally) | 4 h |
| **T3** | Guard on silhouette/visible area rather than total surface area | 5 h |
| **T4** | Retrain GNN critic on per-vertex corruption labels (BCE, AP/ROC-AUC) + `random`/`curvature_only`/`component_size_only` baselines | 6 h |
| **B3** | MeshFix baseline (`pymeshfix`, isolated venv) | 2.5 h |
| **B4** | Screened Poisson baseline (`open3d`, isolated venv) | 3 h |
| **T5** | Volumetric-repair A/B on real Tripo3D output | 4 h |
| **T8/T7** | Commit dependency pins; purge the 2.4 GB torch wheel from git history | 1.5 h |
| **T9** | GSO benchmark, or formally drop it | 0 or 6 h |

### Tier D — future work; specify, do not build

Contrastive VLM scoring (3D-VCD applied), dual-head critic (DEAR applied),
text-prompt input path, human-annotated critic training, Threestudio
integration, full Objaverse.

### Suggested order

`P0 → P1 → P2a → P2b ∥ P3 → B2 → T2/B1 → L4 → T1 → B5 → T6 → T3 → T4`

`P0` first without exception. `P2b` and `P3` run unattended — start them and
write while they compute.

---

## 2. What is already done

Worth stating, because the remaining list above reads longer than the project is
incomplete: the pipeline, six-stage loop, guard, repair (surface + volumetric),
renderer, differentiable renderer, detectors, grounding, both critics, CLIP and
SDS guidance, silhouette loss, three generators, the FastAPI+React app, and two
evaluation harnesses are **built and exercised**. What remains is hardening and
evidence, not architecture.

---

## 3. Is the image/VLM path strong enough?

**No. Your instinct is right, and the evidence is stronger than you realised.**

### 3.1 The VLM is not weak — it is constant

From your own `LMM_vs_Geometric_Detection.md`, every LLaVA severity across
**3 meshes × 6 views = 18 calls**:

| Mesh | True defects | LLaVA severity |
|---|---|---|
| `bunny_clean` | clean | **0.100** |
| `chair_hallucinated` | **15 components**, genus −5 | **0.100** |
| `chair_corrected` | 2 components, genus 8 | **0.100** |

Identical output for a clean mesh and a mesh in **15 disconnected pieces**.

I verified 0.1 is *not* a parse-failure default: the fallbacks in
`_parse_detection` ([lmm_detector.py:287-301](../src/lmm_detector.py#L287-L301))
are 0.90 / 0.55 / 0.25 / 0.05, and parse-uncertain is 0.30. **None is 0.1.** So
0.1 is genuine model output — LLaVA is returning well-formed JSON and answering
0.1 every time.

And the replies are **echoing the prompt**. The prompt
([lmm_detector.py:26-34](../src/lmm_detector.py#L26-L34)) lists *"duplicated
features (Janus faces/limbs), floating disconnected fragments, holes or tunnels
that should not exist, and incoherent or impossible geometry."* LLaVA replies
*"There are no visible geometric hallucinations such as duplicated features,
floating disconnected fragments, holes or tunnels that should not exist, or
incoherent or impossible geometry."* — the prompt's own list, negated.

That is prompt echoing plus anchoring on a low constant, not visual
discrimination. **A detector with zero variance has zero discriminative power,
whatever its accuracy looks like on any single mesh.**

This is also, accidentally, the Random-Pair test from Peng et al. already run:
`HR_random = 100%`.

### 3.2 The CLIP path is separately measured as ineffective

`Final_Evaluation.md` §4b, controlled test (sphere → tall ellipse target):

| Correction | Silhouette IoU before → after |
|---|---|
| CLIP only | 0.001 → **0.001** (no shape change at all) |
| Silhouette loss | 0.001 → **0.723** |

CLIP does *nothing* for geometry. What works — the silhouette loss — is not
image *understanding*; it is differentiable geometric alignment against a
foreground mask. Worth being precise about: the win in §4b belongs to
rasterisation and a mask, not to a vision-language model.

### 3.3 Why this is structural, not a tuning problem

Three independent causes, and only the first is fixable by better prompting:

1. **Prompt design.** Asking a 7B model for a calibrated float on an unfamiliar
   scale invites anchoring. It has no notion of what 0.1 vs 0.6 severity means.
2. **Capacity.** Hallo3D uses **LLaVA-v1.6-34B**. You run **7B at 4-bit** — ~5×
   fewer parameters plus quantisation, on the task's hardest axis (fine-grained
   spatial reasoning).
3. **Domain gap.** Your renders are untextured neutral-grey Phong on black.
   LLaVA was trained on natural photographs. Its notes describe *"a 3D mesh with
   a black background"* — it is describing the render medium, not inspecting
   geometry.

**And the deepest reason, which is a thesis-grade argument:** the defect class
that dominates real generator output is the one renders convey worst.

| Defect | Render signature | Your measured prevalence |
|---|---|---|
| Floaters | Strong — visible detached blobs | Shap-E 9.4% floater mass; Tripo3D ~0% |
| **Tunnels / genus** | **Weak** — an interior tunnel changes no silhouette; only subtle shading | **Shap-E median 4.5, Tripo3D median 7.5 — the dominant defect** |
| Interior shells | **None** — a hidden shell casts no silhouette | Present in raw Shap-E output |

Your `ARCHITECTURE.md` §9 already states the interior-shell case ("render-based
detection is interior-blind"). The measurement extends it: **genus is the most
common defect in both generators, and it is close to invisible in renders.** So
no view-based detector — LLaVA, CLIP, or a perfect one — can be the primary
signal. That is why volumetric re-extraction exists, and it is now an
*evidenced* argument rather than an asserted one.

### 3.4 The good news: your architecture already assumes this

You built it correctly and then oversold it in the write-up.

| Design decision | In code | Now justified by |
|---|---|---|
| `ImageReferenceDetector` excluded from `fused_scores` | [loop.py:629](../src/refinement/loop.py#L629) | §3.2 — CLIP has no geometric effect |
| VLM off by default | `use_vlm` opt-in | §3.1 — constant output |
| Critic is **geometry-only**, no image, no LMM | `critic.py` | §3.3 — renders miss the dominant defect |
| Volumetric re-extraction for interiors | `repair.py` | §3.3 — the only path to interior shells |

**So the fix is mostly writing, not coding.** Stop describing the VLM and CLIP
paths as working detectors. Describe them as **measured negative results that
motivate the geometric architecture.** That is a stronger thesis than claiming a
multi-modal detector that does not discriminate — and an examiner who runs
`--use-vlm` will find the constant 0.1 regardless of what the text claims.

### 3.5 Coding this implies

| ID | Task | Effort | Verdict |
|---|---|---|---|
| **L4** | Adversarial Yes-rate on 23 clean meshes (§1 Tier B) | 1.5 h | **Do it.** Turns §3.1 into a reportable number |
| **V1** | Replace the float-severity prompt with **binary** questions ("Are there floating fragments? Answer yes or no.") — the 3D-POPE protocol | 1 h | **Do it if time.** The one change that might make the VLM discriminate; binary is far easier than a calibrated float |
| **V2** | Report VLM output **variance** alongside mean severity in the study | 20 m | **Do it.** Zero variance is the finding; a mean alone hides it |
| **V3** | Genus-vs-render-severity correlation across the mesh set | 1 h | **Strongest single experiment for §3.3.** If r ≈ 0, view-based detection provably fails on the dominant defect |
| — | Contrastive VLM scoring (3D-VCD) | 2 h+ | Future work — re-runs every slow CPU LLaVA pass |

`V3` is the one I would add to the thesis if only one of these fits: it converts
"renders can't see tunnels" from a plausible claim into a correlation
coefficient, and it independently justifies the whole geometric-critic design.

### 3.6 How to write this up

Do **not** write "our VLM detector underperformed." Write:

> We evaluated whether view-based multimodal detection can localise geometric
> hallucinations in generated meshes. A locally deployed LLaVA-v1.6-7B (Q4)
> produced a **constant severity of 0.100 across all 18 view-mesh pairs**,
> including a mesh fragmented into 15 disconnected components, with replies that
> restate the query's own defect vocabulary. CLIP-based guidance likewise
> produced **no measurable change in silhouette IoU** (0.001 → 0.001). We
> attribute this to three factors: model capacity relative to Hallo3D's 34B
> configuration, a domain gap between untextured renders and natural-image
> pretraining, and — most fundamentally — that the defect dominating our measured
> generator output (spurious handles, median \|genus\| 4.5–7.5) has almost no
> silhouette signature. These findings motivate the geometry-first architecture
> adopted here, in which the correction signal is derived from topological and
> spectral mesh properties rather than from rendered appearance.

That paragraph is honest, it is backed by numbers you already have, it explains
your architecture, and it pre-empts the examiner's question instead of waiting
for it.
