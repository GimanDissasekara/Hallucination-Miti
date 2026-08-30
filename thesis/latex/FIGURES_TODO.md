# Figures to produce

Every entry below currently renders in the PDF as a **highlighted placeholder box
carrying its generation prompt**, so none can reach submission unnoticed.

To insert a real figure, replace the `\figureneeded{...}{...}{...}` call with:

```latex
\begin{figure}[H]\centering
  \includegraphics[width=0.9\textwidth]{figures/fig_1_1_defect_taxonomy}
  \caption{The four classes of geometric hallucination addressed by this research.}
  \label{fig:fig_1_1_defect_taxonomy}
\end{figure}
```

Keep the **same label**, or the in-text `\ref` will break. Put image files in
`figures/`. PDF or PNG at 300 dpi; PDF is preferable for diagrams and charts.

---

## Priority 1 — generate from data you already have

These four are the strongest figures in the thesis because they are real results,
and three of them may already exist on disk.

| Figure | Section | Source |
|---|---|---|
| `fig_7_1_gt_metrics` | 7.5 | `docs/reports/eval/gt_recovery_metrics.png` — may exist; regenerate with `scripts/plot_gt_recovery.py` |
| `fig_7_2_gt_watertight` | 7.5 | `docs/reports/eval/gt_recovery_watertight.png` — same |
| `fig_7_4_eight_case` | 7.9 | `docs/reports/eval/eight_input_vs_old_vs_new.png` — the three-panel comparison |
| `fig_7_3_generator_survey` | 7.7 | **Not yet plotted.** Data is in `docs/THESIS_DAY_PLAN.md` §1 — the 68-mesh table |

`fig_7_3` is worth the effort: it carries the premise of the whole thesis (the
visible defect class is solved, the invisible one is not) and no chart of it
exists yet.

## Priority 2 — architecture and method diagrams

Draw these in draw.io, Mermaid, or TikZ. Several already exist in draft form under
`diagrams/drawio/` and `diagrams/puml/` and can be adapted.

| Figure | Section | Note |
|---|---|---|
| `fig_4_1_pipeline` | 4.5 | The six-stage loop with the guard's rollback path |
| `fig_5_1_architecture` | 5.4 | Five-layer stack; correction layer highlighted |
| `fig_5_2_dataflow` | 5.5 | Sequence diagram, browser → orchestrator → loop |
| `fig_5_3_process` | 5.7 | Two runtime environments + accelerator lock |
| `fig_6_2_workflow` | 6.6 | Implemented pipeline flowchart |
| `fig_4_2_grounding` | 4.9 | Projection + visibility test → per-vertex heatmap |

## Priority 3 — conceptual and illustrative

| Figure | Section | Note |
|---|---|---|
| `fig_1_1_defect_taxonomy` | 1.4 | Four defect classes on real output — render these from meshes you have |
| `fig_2_1_evolution_timeline` | 2.3 | Timeline with the visual-quality vs correctness divergence |
| `fig_3_1_spectral_signature` | 3.6 | Eigenvalue spectra, clean vs hallucinated — plot from your own discriminator |
| `fig_6_1_application` | 6.4 | Screenshot of the running web application |

`fig_6_1` is a genuine screenshot, not an illustration — run the app and capture
it. `fig_3_1` should be plotted from real spectra rather than drawn, since the
code to compute them exists.

---

## Checklist before submission

- [ ] All 14 placeholders replaced
- [ ] Every figure legible at print size (10 pt minimum in labels)
- [ ] Every figure cited in the body text (already true — do not remove the
      `\ref` sentences when swapping figures in)
- [ ] List of Figures regenerated (recompile twice)
- [ ] No `[FIGURE TO BE INSERTED]` box remains in the PDF — search the compiled
      output for that string as a final check
