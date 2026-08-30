# Thesis Completion Plan — 215519C

Audit of the submitted `215519C.pdf` (59 PDF pages / 45 numbered pages) against
**CM 4900 Progress Report and Thesis Guidelines 2026_W**, plus the step-by-step
plan to finish.

**Bottom line:** what exists is a well-written **Interim Progress Report**, which
is exactly what it was meant to be — the guidelines define the Progress Report as
running "up to and including the Implementation chapter," and this document ends
at Implementation. To become a thesis it needs **two new chapters**, and it
carries **a set of factual errors that must be fixed first** because several of
them contradict the system as actually built.

---

## 1. What the guidelines require

Milestone Approach (MA) chapter order:

> Abstract → Literature Review → Technology → Approach → Analysis & Design →
> Implementation → **Evaluation** → **Conclusion and Further Work**

| # | Chapter | In the PDF? |
|---|---|---|
| — | Abstract | ✅ p. iv |
| 1 | Introduction | ✅ p. 1 |
| 2 | Literature Review | ✅ p. 5 |
| 3 | Technology (as *Theoretical Foundations*) | ✅ p. 11 |
| 4 | Approach | ✅ p. 21 |
| 5 | Analysis & Design (**mislabelled "Approach"**) | ⚠️ p. 28 |
| 6 | Implementation | ✅ p. 39 |
| 7 | **Evaluation** | ❌ **missing** |
| 8 | **Conclusion and Further Work** | ❌ **missing** |
| — | References | ✅ p. 43 |
| — | Appendices | ⚠️ heading only, no content |

Universal rules from §3: every chapter needs an Introduction **and** a Summary
(satisfied throughout — good); figures/tables need numbers, titles, captions and
must be cited in text; consistent terminology; IEEE references mandatory.

---

## 2. Errors found

Ordered by how much damage each does in a viva.

### 2.1 Critical — factual claims contradicted by the actual system

| # | Where | The claim | The reality |
|---|---|---|---|
| **E1** | §1.6.1 *and* §6.3 | "NVIDIA RTX 3090/4090 or A100 GPU with **at least 24 GB VRAM**… **64 GB** system RAM"; "tested and profiled on an RTX 3090/4090 class GPU (≥ 24 GB VRAM)" | **RTX 2050, 4 GB VRAM, 16 GB RAM**, AVX2-only Ryzen. Stated twice, in two chapters. |
| **E2** | throughout — **17 occurrences** of "text-to-3D" vs **1** mention of image input | The system is framed end-to-end as text-to-3D built on SDS generation | The pipeline is **image-to-3D**: Shap-E / Tripo3D from a single photo. There is no text-prompt path in the code. |
| **E3** | Reference **[6]** | Cited as *Hallo3D* — the multimodal 3D-hallucination paper — in §1.1, §1.3, §1.4 and §5.2 Rationale 1 | The reference entry is **"Hallo3: Highly Dynamic and Realistic Portrait Image Animation with Video Diffusion Transformer"** — a *face-video animation* paper by different authors. The entire Hallo3D comparison rests on a citation to an unrelated work. |
| **E4** | Reference **[1]** | Cited in §1.1 as the original NeRF ("showed that complex 3D scenes could be represented as continuous functions learned from 2D observations") | The entry is **Latent-NeRF** (Metzer et al., 2022), not Mildenhall et al.'s NeRF. |
| **E5** | §6.3 | "Vision-Language: Hugging Face **transformers** (LLaVA v1.5/1.6 integration)" running a 7B model on a 24 GB GPU | The working path is **LLaVA-v1.6 Q4 GGUF on CPU** via `llama-cpp-python`. The HF path cannot run on the actual hardware. |
| **E6** | §6.2 | "broad compatibility with existing 3D generative toolkits (e.g., **Threestudio**)" | Threestudio was never integrated — it needs ≥12 GB VRAM and is explicitly out of scope. |

### 2.2 Critical — document defects an examiner sees immediately

| # | Where | Problem |
|---|---|---|
| **E7** | §6.6 | A literal unfilled placeholder is in the submitted text: `[IMAGE PLACEHOLDER FOR FIGURE 6.1] Suggested Visual: Insert Figure_6_1_Workflow.png…` |
| **E8** | Ch. 5 | Titled **"APPROACH"** — identical to Chapter 4. Its own §5.1 says it "presents the formal analysis and architectural design," so the content is right and the title is wrong. |
| **E9** | §6.7 | **Two different sections both numbered 6.7** — "Integration of Components" and "Testing During Development". |
| **E10** | List of Appendices | Pure template leftover: *"Appendix A — Sample Questionnaire … 115"*, *"Appendix B — Online Journal Interfaces … 120"*. Neither topic relates to this project, and pages 115/120 do not exist in a 45-page document. |
| **E11** | Chapter headings | Chapter 1 is headed just **"CHAPTER"** (no number); Chapter 6 is **"Chapter 06"** while 2–5 are "CHAPTER 2".."CHAPTER 5". |
| **E12** | §1.5 heading + TOC | **"Noval Approach"** → *Novel*. |

### 2.3 Serious — implementation chapter describes code that is no longer the system

| # | Where | Problem |
|---|---|---|
| **E13** | Code Snippet 6.2 | Documents `refine_mesh(...)` — the **single-pass** function the project no longer uses. The live system is `run_refinement_loop`, a six-stage loop with rollback and a guard. An earlier ablation that drove `refine_mesh` reported `score_delta = 0.0` on every row because it was measuring dead code. |
| **E14** | §6.4.1 | Presents `trimesh.load(force="mesh")` as ensuring meshes are "cleanly concatenated into single verifiable surfaces". It does **not**: it leaves UV-split vertices unmerged, so a textured mesh reads as 160 components when the truth is 2. This is a live bug, documented as a feature. |
| **E15** | Algorithm 6.5 | `INPUT: Initial Mesh M0, **Text Prompt Y**` and `LLaVADetector(R_views, **Y**)` — there is no text prompt anywhere in the system. |
| **E16** | §6.7 (Testing) | "curated set of **21 test meshes** in `3d_samples/`" — those are classic graphics models (Stanford Bunny, dragon, horse), **not generator output**. The abstract's "twenty-one three-dimensional meshes" inherits this. |
| **E17** | §6.7 (Testing) | `smoke_test.py` described as validating "the entire pipeline". It contains **zero assertions** and prints "All tests passed" unconditionally. |
| **E18** | Ch. 6 as a whole | **Omits most of what was built**: the geometry-preservation guard, volumetric re-extraction repair, SDS teacher, CLIP + differentiable silhouette loss, GNN critic training, the generation quality gate, the FastAPI + React application, and the two-virtual-environment process architecture. |

### 2.4 Moderate — references and compliance

| # | Problem |
|---|---|
| **E19** | Only **19 references** for a thesis-level literature review. |
| **E20** | Incomplete IEEE entries — [2], [6], [11], [16], [18], [19] have **no venue and no year** (e.g. *"DREAMFUSION: TEXT-TO-3D USING 2D DIFFUSION"* alone). Guidelines require author(s), year, title, source, pages. |
| **E21** | [2] is set in **ALL CAPS**, inconsistent with every other entry. |
| **E22** | Abstract is missing two required elements from guideline §4: **positioning the extension within the AI body of knowledge**, and an explicit **conclusion** sentence. |
| **E23** | Guideline §9: Analysis & Design "must **not** include algorithms or implementation details" — verify Ch. 5 complies once retitled. |
| **E24** | §1.2 Objective 4 promises "qualitative performance comparisons **against baseline models**" — no baseline has been run as code. Either run one (see `BASELINE_PLAN.md`) or restate the objective honestly. |

---

## 3. The plan

Ordered by dependency. **Phase 0 must come first** — E2 (text-to-3D → image-to-3D)
touches every chapter, and writing Evaluation or Conclusion before fixing it means
writing them wrong.

### Phase 0 · Framing and factual corrections · ~4 h · no new data needed

1. **Fix E2 globally.** Decide the honest framing and apply it everywhere:
   *"AGD is a post-generation correction layer. It is evaluated on image-to-3D
   generators (Shap-E, Tripo3D); the hallucination mechanism it targets —
   2D-prior-driven geometry with no explicit 3D supervision — is shared with
   text-to-3D SDS pipelines."* Then correct all 17 occurrences.
2. **Fix E1** in both places. Replace with the real machine, and **do not treat
   this as an embarrassment** — the 4 GB constraint drove the pure-NumPy
   rasteriser, the pure-PyTorch differentiable renderer, CPU-quantised LLaVA,
   and `GEN_LOCK`. Add a short "Resource constraints and their design
   consequences" subsection. A constraint that visibly shapes a methodology is a
   strength; an unstated one is a hole.
3. **Fix E8, E11, E12** — retitle Chapter 5 to **"Analysis and Design"**, make
   chapter headings uniform, correct "Noval".
4. **Delete E7** (the placeholder) and produce the actual Figure 6.1, or remove
   the section.
5. **Renumber E9** (6.7 → 6.7 / 6.8, cascade to Summary).
6. **Replace E10** with the appendices this thesis will actually have (§Phase 5).

### Phase 1 · Citation repair · ~2 h

7. **Fix E3 — highest single-item priority.** Replace [6] with the real paper:
   *H. Wang, J. Cao, J. Liu, X. Zhou, H. Huang, R. He, "Hallo3D: Multi-Modal
   Hallucination Detection and Mitigation for Consistent 3D Content Generation,"
   NeurIPS 2024.* Then re-verify every claim attributed to [6]; the mechanism
   details are in `docs/LITERATURE_INTEGRATION.md` §1.
8. **Fix E4** — cite Mildenhall et al. NeRF separately from Latent-NeRF.
9. **Fix E20/E21** — complete every entry to IEEE (author, year, title, venue,
   pages). Use Zotero as the guidelines suggest.
10. **Fix E19** — the four papers already read (`Hallucination detection research
    papers/`) plus their key references give a straightforward path to ~35–40.
    `docs/LITERATURE_INTEGRATION.md` has the analysis ready to cite.

### Phase 2 · Make Chapter 6 describe the real system · ~3 h

11. **Fix E13** — replace Code Snippet 6.2 with the actual six-stage
    `run_refinement_loop`, including rollback and step-size backoff.
12. **Fix E15** — remove `Text Prompt Y` from Algorithm 6.5; the conditioning
    signal is the input photograph.
13. **Fix E14** — fix the loader bug in code first (`P0` in
    `docs/REMAINING_WORK.md`), then describe it correctly. The UV-seam trap is
    worth a short methodology note: topological metrics require position-welded
    meshes, and reporting them on UV-split input is a silent, severe error.
14. **Fix E17** — either give `smoke_test.py` real assertions (`T6`) or describe
    the testing honestly. Do not claim validation that does not exist.
15. **Fix E18** — add subsections for the guard, volumetric repair, SDS, CLIP +
    silhouette loss, GNN training, the quality gate, and the web application.
    `docs/ARCHITECTURE.md` already contains all of this in citable form.

### Phase 3 · Generate the evidence Chapter 7 needs · ~6 h, mostly unattended

Work items and their rationale are in `docs/REMAINING_WORK.md`; run in this
order and start them early so they compute while you write Phases 0–2.

16. **P0** — mesh-loader welding fix (30 min). *Blocks everything*: every
    textured-mesh number is currently wrong.
17. **P1** — generator defect survey (1 h). Produces a genuinely new result: the
    measured comparison across Shap-E / Tripo3D / TripoSR.
18. **P2a/P2b** — split meshes into `defective` / `clean` by a **written-down
    rule**, re-run the ablation on both (3–4 h, unattended). This is why the
    current before/after looks flat — the existing set is near-clean.
19. **P3** — "does no harm" run on clean and Tripo3D meshes (1 h). The guard's
    central safety claim, never measured end to end.
20. **B2** — the `voxel_plain` baseline (1.5 h). **The one baseline that matters**:
    without it, "voxel beats surface" is equally explained by "voxelisation beats
    surface", crediting nothing to this work. Also the cheapest partial answer to
    objective 4 / **E24**.

### Phase 4 · Write Chapter 7 — Evaluation · ~5 h

Guideline §11 requires: evaluation strategy, experimental setup, datasets/test
cases, participants (if applicable), performance metrics, results as
tables/graphs/charts — and it **must align directly with the Approach chapter**.

21. **7.1 Introduction** · **7.2 Evaluation strategy** — state the two traps the
    design avoids (circularity; distance-to-input is not distance-to-truth) and
    why ground-truth recovery is the headline. `Final_Evaluation.md` §1 is ready.
22. **7.3 Experimental setup and datasets** — ModelNet10 solidification, the
    corruption model, the real-mesh corpus, and the **stated** defective/clean
    split rule from step 18.
23. **7.4 Metrics** — Chamfer, HD95, normal consistency, components, genus,
    watertightness; why topology is the method-agnostic headline.
24. **7.5 Results** — GT-recovery table, the defective/clean ablation, the
    generator comparison (step 17), the `voxel_plain` baseline (step 20), and the
    "does no harm" safety result (step 19).
25. **7.6 Statistical treatment** — paired Wilcoxon with effect sizes. **Raise
    N from 10 to ≥ 20** (`B5`): at N=10 the smallest attainable p is ≈0.002, so
    with several comparisons almost nothing can reach significance regardless of
    how good the method is.
26. **7.7 Qualitative results** — 3–5 before/after figures across defect classes,
    **including the "8" failure case**. It is the most credible moment in the
    current evidence and it pre-empts the obvious question.
27. **7.8 Threats to validity** · **7.9 Summary**.

> **On the VLM detector:** report it as a **measured negative result**, not a
> working component. The local LLaVA path returns a constant severity of 0.100
> across every view measured — clean meshes and a mesh in 15 disconnected pieces
> score identically. A detector with zero variance has zero discriminative power.
> Reported honestly, with the render-blindness argument (spurious handles, the
> dominant defect in both generators, have almost no silhouette signature), this
> *justifies* the geometry-first architecture instead of undermining it. Draft
> paragraph in `docs/REMAINING_WORK.md` §3.6.

### Phase 5 · Write Chapter 8 — Conclusion and Further Work · ~2 h

Guideline §12 requires: quantitatively summarise achievements; state achievement
of **each** objective; discuss limitations; describe encountered problems;
suggest realistic future work (concise).

28. **8.2 Achievement of objectives** — one subsection per §1.2 objective, each
    with a number and a pointer to where it is evidenced. Objective 4 is the one
    to be careful with (**E24**).
29. **8.3 Limitations** — no external baseline beyond `voxel_plain`; critic
    trained on synthetic corruption; N=8 for Tripo3D; VLM path non-functional;
    no human evaluation.
30. **8.4 Problems encountered** — the AVX512 crash, the CUDA/VRAM ceiling, the
    UV-seam loader trap, the dead-code ablation. These are real research
    experience and the chapter explicitly asks for them.
31. **8.5 Further work** — contrastive VLM scoring, dual-head critic, MeshFix /
    Poisson baselines, human evaluation. Keep it short; the guidelines say concise.

### Phase 6 · Appendices, front matter, compliance pass · ~3 h

32. **Appendices** — replace the template junk (**E10**) with: reproduction
    commands, the full per-mesh results table, extended implementation detail,
    and the user guide for the web application.
33. **Front matter** — regenerate TOC / List of Figures / List of Tables after
    renumbering; add new abbreviations (CD, HD95, NCS, IoU, GT).
34. **Abstract** — fix **E22** (add positioning within the AI body of knowledge
    and a conclusion sentence), and remove the "twenty-one meshes" claim
    (**E16**) in favour of the real evaluation corpus.
35. **Compliance sweep** — every figure and table cited in text; every in-text
    citation present in the reference list; consistent terminology; each chapter
    opens with an Introduction and closes with a Summary.

---

## 4. Effort summary

| Phase | Work | Time |
|---|---|---|
| 0 | Framing + factual corrections | ~4 h |
| 1 | Citation repair | ~2 h |
| 2 | Chapter 6 → real system | ~3 h |
| 3 | Run experiments | ~6 h (mostly unattended) |
| 4 | **Chapter 7 — Evaluation** | ~5 h |
| 5 | **Chapter 8 — Conclusion** | ~2 h |
| 6 | Appendices, front matter, compliance | ~3 h |
| | **Total** | **~25 h ≈ 3–4 focused days** |

**Money cost: $0.** Nothing in this plan requires the optional API detector.

### If time is short

Phases **0, 1, 4, 5** are the non-negotiable core — a thesis missing Evaluation
and Conclusion is incomplete by definition, and E1/E2/E3 are factual errors
rather than matters of polish. Phase 3 can fall back to re-running only **P0 +
P2** and reporting a smaller results set honestly.

### The single highest-value hour

**Fix E3.** The entire research gap is argued against Hallo3D, and the citation
currently points at a portrait-video-animation paper. One corrected reference
repairs the foundation of the whole argument.
