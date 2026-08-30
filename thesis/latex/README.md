# Thesis — LaTeX source

**Adversarial Geometric Distillation Based Mitigating Hallucinations in 3D Model
Generation** — N D G S Dissasekara (215519C), BSc (Hons) in Artificial
Intelligence, University of Moratuwa, 2026.

## Building

No LaTeX distribution is installed on this machine, so **this source has not been
compiled**. Install one, or use Overleaf.

```bash
pdflatex main.tex
pdflatex main.tex     # second pass resolves TOC, LoF, LoT and cross-references
```

No `bibtex`/`biber` run is needed — the bibliography is a manual
`thebibliography` environment, so it compiles with `pdflatex` alone.

**Overleaf:** upload this whole `latex/` folder, set the main document to
`main.tex`, and set the compiler to pdfLaTeX.

**Locally on Windows:** install MiKTeX, which fetches missing packages on demand.

Packages used are all standard: `geometry`, `mathptmx`, `setspace`, `graphicx`,
`booktabs`, `tabularx`, `longtable`, `float`, `caption`, `enumitem`, `listings`,
`xcolor`, `fancyhdr`, `titlesec`, `tocloft`, `hyperref`, `microtype`, `amsmath`.

## Layout

```
main.tex                     preamble, formatting rules, figure-placeholder macro
chapters/
  00a_cover.tex              cover page + title page (unnumbered)
  00b_frontmatter.tex        declaration, dedication, acknowledgement, abstract,
                             TOC, LoF, LoT, abbreviations, appendix list
  01_introduction.tex   .. 08_conclusion.tex
  99_references.tex          IEEE, alphabetical by first author, numbered
  99_appendices.tex          A: reproduction commands · B: per-mesh results
                             C: configuration defaults · D: user guide
figures/                     put figure files here (currently empty)
FIGURES_TODO.md              the 14 outstanding figures, with generation prompts
```

## Formatting implemented

| Rule | Where |
|---|---|
| Margins: left 1.6 in, others 1.0 in | `geometry` in `main.tex` |
| Times New Roman 12 pt, 1.5 spacing | `mathptmx` + `setspace` |
| No page number on title page | `\pagestyle{empty}` before `00a_cover` |
| Roman numerals for preliminary pages | `\pagenumbering{roman}` |
| Arabic from Chapter 1 | `\pagenumbering{arabic}` reset before `01_introduction` |
| Page numbers centred at foot | `fancyhdr`, `\fancyfoot[C]` |
| Arabic section numbering (1, 1.1, 1.1.1) | `report` class default |
| References alphabetical, numbered `[n]` | `99_references.tex` — `\bibitem` order **is** the numbering |

## Before submitting

1. **Verify every reference in Zotero.** Entries were compiled from the papers in
   the project corpus and from publisher records, but page ranges and venues for
   several could not be confirmed offline. Lines carrying a `% CHECK` comment in
   `99_references.tex` are the ones to prioritise.
2. **Replace all 14 figure placeholders** — see `FIGURES_TODO.md`. Each currently
   renders as a visible highlighted box, so they cannot be missed.
3. **Insert Appendix B** from the per-mesh benchmark results file.
4. **Fill in the supervisor's name and the signature dates** in
   `00b_frontmatter.tex` if they have changed.
5. **Recompile twice** so the TOC, List of Figures and List of Tables are current.
6. Search the compiled PDF for `[FIGURE TO BE INSERTED]` — it must return nothing.

## What changed relative to the submitted interim report

The interim report (`215519C.pdf`) was audited against the CM 4900 guidelines
before this rewrite; the audit is in `docs/THESIS_COMPLETION_PLAN.md`. The
substantive corrections carried into this source:

- **Framing.** The system was described throughout as text-to-3D built on SDS
  generation. It is image-to-3D, and there is no text-prompt path in the code.
  Corrected in every chapter, including the removal of `Text Prompt Y` from the
  algorithm listing.
- **Hardware.** The interim claimed an RTX 3090/4090-class GPU with ≥24 GB VRAM
  and 64 GB RAM, in two separate chapters. The real machine is an RTX 2050 with
  4 GB and 16 GB RAM. Now stated accurately and used as an architectural driver.
- **Citation `[6]`.** Cited as *Hallo3D* throughout the argument, but the entry
  pointed at *Hallo3* — an unrelated portrait-video animation paper. The entire
  research-gap argument rested on it. Corrected.
- **Citation `[1]`.** Cited as the original NeRF; the entry was *Latent-NeRF*.
  Both are now present and cited correctly and separately.
- **Chapter 5** was titled "Approach", identical to Chapter 4. Retitled
  "Analysis and Design", and implementation detail moved out of it per
  guideline §9.
- **Chapter 6** described a single-pass function the pipeline no longer uses, and
  omitted the guard, volumetric repair, SDS, the silhouette loss, critic
  training, the quality gate and the web application. Rewritten against the
  actual code.
- **Two new chapters**, Evaluation and Conclusion, which the interim did not have.
- **References** expanded from 19 to 48, with complete IEEE entries.
- The literal `[IMAGE PLACEHOLDER FOR FIGURE 6.1]` string, the duplicated section
  number 6.7, and the template's unrelated appendix list were all removed.
