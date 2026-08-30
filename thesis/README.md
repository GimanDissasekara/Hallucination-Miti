# Thesis — working drafts

Chapter-by-chapter rewrite of **215519C**, built to the CM 4900 *Progress Report
and Thesis Guidelines 2026_W*. Each chapter is a separate Markdown file, merged
into the final document at the end.

Audit that drove this rewrite: [../docs/THESIS_COMPLETION_PLAN.md](../docs/THESIS_COMPLETION_PLAN.md)

---

## Chapter status

| # | File | Title | Status |
|---|---|---|---|
| — | `00_abstract.md` | Abstract | ⬜ not started |
| 1 | [`01_introduction.md`](01_introduction.md) | Introduction | ✅ **draft complete** |
| 2 | `02_literature_review.md` | Geometric Hallucination in Generative 3D Content | ⬜ not started |
| 3 | `03_technology.md` | Spectral and Topological Foundations for Mesh Quality Assessment | ⬜ not started |
| 4 | `04_approach.md` | A Novel Approach to Geometrically Grounded Hallucination Correction | ⬜ not started |
| 5 | `05_analysis_and_design.md` | Analysis and Design | ⬜ not started |
| 6 | `06_implementation.md` | Implementation | ⬜ not started |
| 7 | `07_evaluation.md` | Evaluation | ⬜ not started |
| 8 | `08_conclusion.md` | Conclusion and Further Work | ⬜ not started |
| — | [`references.md`](references.md) | References (IEEE) | 🔄 running list |
| — | `appendices.md` | Appendices | ⬜ not started |

**Order matters.** Chapters 7 and 8 are the two the submitted document is missing;
everything before them is a correction pass. The abstract is written **last**,
once the evaluation numbers are final.

---

## Conventions

**Citations.** Numeric IEEE, assigned in order of first appearance across the
whole thesis. Because Chapter 1 is written first, it holds `[1]`–`[n]` and later
chapters continue the sequence. `references.md` is the authoritative list —
add there whenever you cite something new, and never reuse a number.

> ⚠️ Every reference in `references.md` must be **verified in Zotero** before
> submission. The previous draft cited *Hallo3* (a portrait-video-animation
> paper) throughout where it needed *Hallo3D*; that error is the reason this
> convention exists.

**Structure.** Every chapter opens with an *Introduction* section and closes with
a *Summary* section — a hard requirement of guideline §3.

**Figures and tables.** Numbered per chapter (Figure 1.1, Table 2.3), each with a
caption, and **every one cited in the body text**. Placeholders are marked
`> 🔲 FIGURE NEEDED:` so they are impossible to miss — the previous draft shipped
with a literal `[IMAGE PLACEHOLDER FOR FIGURE 6.1]` left in §6.6.

**Terminology.** Fixed choices, used consistently:

| Use | Not |
|---|---|
| geometric hallucination | artefact, error, defect (except when quoting) |
| image-to-3D generation | text-to-3D (the system takes a photograph) |
| correction layer / post-generation correction | mitigation, repair (except the repair *stage*) |
| critic (per-vertex) vs discriminator (per-mesh) | scorer, evaluator |

**Honesty rules carried from the audit.** Claim only what the code does and the
data shows. Where a component under-performs — notably the vision-language
detector — report the measurement, not an aspiration.
