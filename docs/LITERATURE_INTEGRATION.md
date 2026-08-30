# What to Take From the Five Hallucination Papers

Read 2026-07-30 from `Hallucination detection research papers/`. This document
records what each paper actually contains, what transfers into AGD, and what does
not — so the thesis cites them for the right reasons.

---

## 0. The most important thing to notice first

**Only one of the five papers is about your problem.**

| Paper | Venue | What it is actually about |
|---|---|---|
| **Hallo3D** | NeurIPS 2024 | **Geometric hallucination in generated 3D content** — your problem |
| Understanding & Evaluating Hallucinations in 3D-VLMs | arXiv 2502.15888 (Feb 2025) | Language hallucination in 3D-LLM *scene description* |
| 3D-VCD | arXiv 2604.08645 (Apr 2026) | Language hallucination in 3D *embodied agents* |
| 3D-GRAND | CVPR 2025 | Dataset + benchmark for 3D-LLM *scene grounding* |
| DEAR | AAAI 2026 | Entity hallucination in 3D *radiology report generation* |

The other four use the word "hallucination" for a **different phenomenon**: a
language model saying something untrue about a 3D scene. Yours is a generator
inventing geometry that should not exist. Citing them as if they were the same
problem is the fastest way to lose credibility.

**Turn this into a contribution instead.** None of these papers defines the term
precisely enough to separate the two, and that is a gap you can fill in one page:

> **Chapter 2 subsection: "Two meanings of 3D hallucination."**
> *Semantic 3D hallucination* — a multimodal model generating text inconsistent
> with a 3D scene (3D-GRAND, 3D-VCD, Peng et al., DEAR). Measured with
> language metrics: precision/recall over mentioned objects, ROUGE, Yes-rate.
> *Geometric 3D hallucination* — a generative model synthesising structure with
> no support in the conditioning signal (Hallo3D, this work). Measured with
> topological and surface metrics: components, genus, Chamfer, watertightness.
> The two share a name, a cause (over-reliance on learned priors when evidence
> is weak or absent), and almost none of their methodology.

That paragraph makes your literature review look deliberate rather than
keyword-assembled, and it is the correct reading of these five papers.

---

## 1. Hallo3D — your direct competitor. Read this section closely.

You now have the actual mechanism, so you can stop describing Hallo3D
approximately.

### What it actually does

Three modules, all operating **during generation**, inside the SDS loop:

1. **Multi-Modal Hallucination Detection** — feed one rendered view + a 3D-aware
   prompt to an LMM. Output is parsed **by regular expression** into an
   *enhanced negative prompt* (text, e.g. `"multi-head, unnatural lighting,
   distorted color, long neck"`).
2. **Prompt-Enhanced Re-consistency** — DDIM-invert the render to noise, re-denoise
   under that negative prompt to get a "re-consistent" image `x̂₀`, then train the
   3D model on `L_CG = E[(x̂₀ − x₀)]` — **an MSE loss in image space**.
3. **Multi-view Appearance Alignment** — attention where K,V come from a chosen
   focal view and Q from all four views, aligning colour/texture across views.

Final objective: `L = L_SDS + w·L_CG` with **w = 0.1**.

### Facts worth quoting in your thesis

| Detail | Value |
|---|---|
| LMM used | **LLaVA-v1.6-34B**, locally deployed (GPT-4V in the case study only) |
| Hardware | NVIDIA **V100** |
| Cost | GaussianDreamer 28→38 min; DreamFusion 51→66 min (**+20–30%**) |
| `L_CG` schedule | Started **late** (iter 1000 of 1200; 2200 of 2500), computed **every 4 iterations** |
| Text-to-3D eval | 80 ChatGPT-generated prompts, **16 cameras over 360°**, CLIP-Score B/32, B/16, L/14 |
| Image-to-3D eval | **60 objects from GSO + Objaverse**, CD, Vol-IoU, PSNR, SSIM, LPIPS |
| User study | **58 volunteers**, 32 video sets, 120-frame videos, 3 criteria, 1–10 scale |
| Ablation | w/o A, w/o B, w/o C, w/o C & P⁻, Baseline — with a quantitative CLIP-Score table |

### The four differences that define your contribution

Write these as a table in Chapter 2. Each one is defensible.

| | Hallo3D | AGD (yours) |
|---|---|---|
| **When it acts** | **During** generation, inside the SDS loop | **After** generation, on a finished mesh |
| **What it needs** | Access to the optimiser, the diffusion model, and the 3D representation | Only the mesh (+ optionally the photo) |
| **Detection output** | A **text** negative prompt, regex-parsed | **Per-vertex weights** localising the defect |
| **Correction acts on** | 2D pixels (`L_CG` is an image-space MSE) | **Mesh geometry and topology** directly |
| **Can fix topology?** | **No** — pixel losses cannot change genus or component count | **Yes** — that is what the repair stage is for |

**The first two rows are your strongest claim, and the Tripo3D finding proves it
matters.** Hallo3D cannot be applied to a mesh from a closed commercial API —
there is no SDS loop to hook into, no negative prompt, no access to the
optimiser. Your measurement that Tripo3D output carries a median genus of 7.5
therefore describes defects that **Hallo3D's approach structurally cannot
reach**, on the class of generator practitioners actually use. State it exactly
that way.

Row five is the sharpest technical point: `L_CG` is `E[(x̂₀ − x₀)]` on images.
No image-space loss can change a mesh's Euler characteristic. Hallo3D fixes
*appearance* inconsistency (Janus faces, colour drift); it cannot remove a
tunnel. Your §2.3 topology results are in a category Hallo3D does not address.

### Two places Hallo3D *validates* design choices you already made

Use these — a citation that supports an existing decision is worth more than a
new experiment.

1. **The semantic-completeness gate.** Hallo3D §3.4: if the detector `Dψ` cannot
   parse a structure, it returns `None` and `L_CG` is skipped entirely —
   *"This prevents further exacerbating the quality of images already of poor
   quality."* That is **precisely** the rationale behind your generation quality
   gate (`GATE_MAX_SCORE = 0.45`, re-roll rather than refine) and your guard's
   self-rejection. Cite it: an independent NeurIPS paper reached the same
   conclusion — do not attempt correction on input too degraded to correct.
2. **Their stated limitation is your precondition finding.** Hallo3D Appendix D:
   *"the quality of our experimental results is inherently tied to the
   performance of the baseline models."* Your `Final_Evaluation.md` §4 says
   *"refinement quality is upper-bounded by generation quality."* **Same finding,
   independently reached.** Right now yours reads like an apology for the "8"
   case. Cited against Hallo3D, it reads as a known property of the entire
   generation-detection-correction paradigm. This is the single cheapest
   upgrade in this document — one sentence and one citation.

### One adaptation to document

Hallo3D uses **LLaVA-v1.6-34B on a V100**. You use **LLaVA-v1.6-Mistral-7B Q4 on
CPU**. Same model family, ~5× fewer parameters, 4-bit. Add it to your scope-
adaptations table with the 4 GB VRAM justification — and note that it makes the
LMM's *reliability* an open question, which motivates §2 below.

---

## 2. The best experiment in these papers for you — LMM grounding tests

This is the highest-value transferable idea, it costs ~1.5 h, and it converts an
**asserted** claim in your proposal into a **measured** one.

Your proposal claims the LMM suffers "secondary reasoning hallucinations" — it
misses or misreports real geometric defects. `LMM_vs_Geometric_Detection.md`
shows this qualitatively. Three of these papers give you published protocols to
**quantify** it.

### 2.1 Random-pair test (Peng et al. §5.2, "Random Point Cloud Pair")

> *"We select a random point cloud and ask the model the same question on both
> the original and new point clouds. If the answers are identical, it's
> considered a hallucination, indicating the model doesn't integrate visual
> context and just maps the question to a fixed answer."*

Their formula: `HR_random = (1/N) Σ 1(ROUGE(a_ij, a_ik) > 0.66)`

**Your version:** run the LLaVA detector on renders of a **clean** mesh and a
**badly defective** mesh with the identical prompt. If the reported severity and
the flagged defect text are the same, the detector is answering the *prompt*,
not the *geometry*. Report `HR_random` over your mesh set.

### 2.2 Over-affirmation / Yes-rate (3D-GRAND's 3D-POPE, 3D-VCD)

3D-POPE poses **existence questions** and splits them three ways —
**Random / Popular / Adversarial**. 3D-VCD reports **Yes-rate** as the
over-affirmation measure, reducing it by 10.9–24.7%.

**Your version — and the Adversarial split is the one that matters:**

| Split | Question asked | What a wrong answer means |
|---|---|---|
| Random | "Are there inconsistencies?" on a random mesh | Baseline |
| Popular | "Are there floating fragments?" on meshes that have them | Sanity — should be caught |
| **Adversarial** | "Are there floating fragments?" on a **verified clean** mesh | **A "yes" is a pure false positive** |

You have exactly the data for this: **23 clean Shap-E meshes** (1 component,
genus ≤ 2) and **31 defective ones**, with the geometric ground truth already
computed. The Adversarial Yes-rate is a single number that tells you whether
your VLM detector is usable as a gate — and reporting it honestly is far
stronger than leaving the question open.

### 2.3 Why this is worth doing today

- It needs **no new model, no new dependency, no GPU** — LLaVA already runs on CPU.
- It uses meshes already on disk with labels already computed.
- It produces a **number** for the claim your proposal is built on.
- It is methodologically backed by three separate papers, so the protocol is not
  something you invented to flatter your result.
- **Either outcome is publishable.** High Adversarial Yes-rate → measured
  evidence for the secondary-hallucination claim, and a principled reason your
  architecture keeps the LMM *out* of `fused_scores`. Low → your VLM detector is
  better than expected, which is also a result.

That last point deserves emphasis: your architecture **already** excludes
`ImageReferenceDetector` from `fused_scores` on the grounds that a whole-image
signal has no per-vertex locality. If the Adversarial Yes-rate is high, that
design decision becomes *empirically justified* rather than merely reasoned.

---

## 3. 3D-VCD — a real method idea, if there is time

3D-VCD's core mechanism is **contrastive decoding over deliberately corrupted 3D
input**: perturb the scene (category swaps, coordinate/extent corruption), run
the model on both, and **suppress predictions insensitive to the perturbation**,
because insensitivity means the answer came from language priors rather than
evidence. Training-free, inference-time.

**Transferred to your VLM detector:**

```
severity_contrastive = f_LMM(views(mesh)) − f_LMM(views(corrupt(mesh)))
```

You already have `corrupt_mesh` (floaters / holes / interior shell) from the GT
benchmark, so the corruption operator exists. The subtraction cancels the LMM's
constant prior-driven response and keeps only the geometry-sensitive component.

**Honest assessment:** this is a genuine small contribution — "inference-time
contrastive detection for geometric hallucination in generated meshes" — and the
sign is backwards from 3D-VCD (they corrupt to suppress; you corrupt to
calibrate). But it is **~2 h plus a re-run of every VLM pass**, and LLaVA on CPU
is your slowest component. **Do not attempt this today.** Write it as future
work with the mechanism specified; a well-specified future direction with a
2026 citation reads well and costs nothing.

---

## 4. DEAR — one architectural idea, one validation

The radiology paper is the furthest from your work, but its central argument
transfers cleanly.

**Its argument:** medical entities split into two classes with different
geometry — **organs** ("clear feature boundaries, stable topological structure,
well-defined spatial location") and **lesions** ("vague delineation, disordered
topological configuration, shifting spatial position"). A single unified
cross-attention handles both badly, so DEAR uses **two parallel streams**.

**Applied to your critic — this is a real finding about your architecture.**
Your `HeuristicCritic` is one fixed linear blend `0.15/0.15/0.35/0.35` over four
features, and the GNN is one head, for **every** defect type. But your own
defect taxonomy splits exactly along DEAR's axis:

| Defect class | Character | Right signal |
|---|---|---|
| **Floaters** | Discrete, bounded, disconnected — "stable structure" | Component size (feature 4) |
| **Tunnels / genus, interior shells** | Distributed, irregular, no clean boundary — "disordered topology" | Curvature + spectral, non-local |

A **dual-head critic** — one branch for connectivity defects, one for topological
/ surface defects, fused rather than pre-blended — is a well-motivated
architectural proposal with an AAAI-26 citation behind it. **Pair it with T4**
(retraining on per-vertex corruption labels), where you will have per-defect-type
labels anyway and can measure whether the split helps. Future work for today.

Two smaller items:

- **Validation you can use now.** DEAR's OGCA preserves spatial connectivity via
  **morphological dilation** of the top-k retrieved tokens. Your
  `build_region_weights` dilates the top `top_fraction` of critic scores by
  `expand_hops` graph hops — the *same* principle (localise, then dilate to
  preserve connectivity). Cite it as independent support for a choice you have
  already implemented and can already justify.
- **A cheap 5th critic feature.** DEAR refines lesion boundaries with **3D
  residual Laplacian filtering**. The mesh analogue is the per-vertex
  displacement between the mesh and a lightly smoothed copy — high-frequency
  defect energy. You **already compute a smoothed copy** for the guard's loss
  reference, so this is nearly free. It is distinct from your curvature-anomaly
  feature (which is normal-based and local); this one measures how much smoothing
  *moves* a vertex.

---

## 5. What does *not* transfer — do not cite these for these purposes

| Item | Why not |
|---|---|
| 3D-POPE / HEAL benchmarks as *your* benchmark | They test object-existence QA in indoor scans. Your unit of analysis is a single generated mesh. Borrow the **protocol design** (Random/Popular/Adversarial, Yes-rate); do not report scores on them. |
| ROUGE / BLEU / METEOR / precision-recall over objects | Language metrics. Meaningless for mesh geometry. |
| 3D-GRAND as training data | 40K household *scenes* with grounded language. Nothing to do with per-vertex geometric defect labels. Your synthetic corruption (T4) remains the right source. |
| Peng et al.'s three "causes" (frequency distribution, object correlation, attribute diversity) | Causes of *dataset*-induced language bias. Your defects come from SDS view-overfitting and marching-cubes extraction — a different mechanism. Do not claim shared causes beyond the generic "over-reliance on priors when evidence is absent." |
| DEAR's architecture as a whole | Volume–phrase cross-attention for report generation. Only the dual-stream *principle* transfers. |
| Hallo3D's CLIP-Score numbers as a comparison against yours | Different generators, different data, different task. Reporting the same *metric* is fine; putting their number beside yours in a results table is not a valid comparison. |

---

## 6. Do this today, in this order

Ranked by thesis value per hour. Items 1–3 are **writing only** — no compute, no
risk — and they are also the highest-value items.

| | Task | Time | Type |
|---|---|---|---|
| **1** | **Hallo3D positioning table** (§1) — the five-row when/what/how comparison. Replaces every vague sentence about Hallo3D with mechanism-level precision. | ~1 h | Writing |
| **2** | **Cite Hallo3D Appendix D against your precondition finding** (§1). Turns your weakest-looking caveat into a paradigm-level property. | ~10 min | Writing |
| **3** | **"Two meanings of 3D hallucination" taxonomy** (§0) — positions all five papers and defines your scope. | ~1 h | Writing |
| **4** | **Adversarial Yes-rate on the 23 clean meshes** (§2.2) — one number, existing data, existing model, three citable protocols. | ~1.5 h | Compute |
| **5** | `HR_random` clean-vs-defective pair test (§2.1) | ~1 h | Compute |
| **6** | Small user study (5–10 raters, 3 criteria, 1–10) — you currently have **zero** human evaluation; Hallo3D has 58 raters | ~1.5 h | Survey |
| — | Contrastive VLM scoring (§3), dual-head critic (§4) | — | **Future work** |

Items 1–3 cost ~2 hours of writing and are worth more than any experiment in
this list, because they fix how your entire contribution is framed relative to
the one paper an examiner in this area will definitely know.

If item 6 feels unaffordable, note that Hallo3D's user study is the part of their
evaluation you cannot match on hardware but *can* match on method — and the
absence of any human evaluation is a gap an examiner can raise in one sentence.
