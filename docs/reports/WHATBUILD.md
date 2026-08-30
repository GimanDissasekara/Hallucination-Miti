# WHATBUILD — EXP_06: what this project is, what's built, and what's next

> **One line:** Turn a single **photo** into a 3D mesh, then **detect** and
> **correct** the geometry the generator *hallucinated* on the unseen side — with
> a live browser dashboard and an auto-written report for every model.

This document is a plain-language map of the whole project: the research idea, the
architecture, everything implemented so far (including the most recent work), the
measured results, the known gaps, and concrete suggestions to push it further.

---

## 1. The research idea

**Adversarial Geometric Distillation (AGD).** A single-view image→3D model only
ever sees *one side* of an object, so it must **invent** the hidden geometry. That
invention shows up as:

- **Floaters / extra bodies** — disconnected junk pieces.
- **Holes & tunnels** — wrong topology (genus > 0).
- **Janus artifacts** — the front face duplicated onto the back.
- **Surface noise / phantom geometry** — spikes and blobs.
- **Internal structure** — nested inner shells and walls *inside* the mesh that no
  external view can ever see (especially from SDF-based generators like Shap-E).

The project **measures** these hallucinations, **corrects** what is correctable,
and **reports** the before→after change with quantitative metrics.

```
   photo            generator            AGD detect+correct           output
 ┌────────┐  image ┌──────────┐  .obj  ┌───────────────-────┐  mesh ┌──────────┐
 │ chair  │ ─────► │ Shap-E / │ ─────► │ repair → render →  │ ────► │ corrected│
 │  .jpg  │        │ TripoSR /│ (hall- │ detect → ground →  │       │  mesh +  │
 └────────┘        │ Tripo3D  │ ucin.) │ refine  (loop)     │       │  report  │
                   └──────────┘        └────────────────-───┘       └──────────┘
```

---

## 2. End-to-end flow

1. **Generate** — a photo becomes a `.obj` mesh (one of three selectable generators).
2. **Repair** — structural cleanup (merge verts, drop floaters, close holes).
3. **Render** — a software renderer produces multi-view RGB / depth / normal /
   silhouette / edge images from cameras placed around the mesh.
4. **Detect** — pluggable detectors score *per-view hallucination severity*.
5. **Ground** — those view severities are projected back onto the actual mesh
   vertices (z-buffer visibility test) → a per-vertex "where is it wrong" weight.
6. **Refine** — a mesh optimizer moves vertices, weighted toward the flagged
   regions, without destroying valid shape (a geometry-preservation guard).
7. **Score & report** — topology + spectral + geometry metrics, before vs. after,
   written to a Markdown report; the loop can also stream every step live.

---

## 3. Architecture — component by component

### Generators (photo → mesh)
| Generator | Script | License / notes |
|---|---|---|
| **Shap-E** (default) | [scripts/shape_e_generate.py](scripts/shape_e_generate.py) | MIT, ~4 GB VRAM; decodes an implicit **SDF** field |
| **TripoSR** | [scripts/triposr_generate.py](scripts/triposr_generate.py) | MIT; structural floaters/genus noise |
| **Tripo3D** | [scripts/tripo3d_generate.py](scripts/tripo3d_generate.py) | Online API, best quality; needs credits |

All three share one I/O contract (`--images`, `--output`, writes `<stem>_*.obj`),
so the rest of the pipeline is generator-agnostic.

### Detection
| Piece | File | Role |
|---|---|---|
| Discriminator | [src/discriminator.py](src/discriminator.py) | Topology (components / genus / Euler) + spectral score |
| View consistency | [src/view_consistency.py](src/view_consistency.py) | Cross-view appearance / Janus / depth-tear / silhouette checks |
| Detectors (pluggable) | [src/refinement/detectors.py](src/refinement/detectors.py) | `Consistency`, `Janus`, `DepthAnomaly`, `VLM` (LLaVA) → max-fused per-view severity |
| Critic | [src/critic.py](src/critic.py) | Per-vertex anomaly scoring (heuristic; optional GNN) |
| VLM detector | [src/lmm_detector.py](src/lmm_detector.py) | Optional local LLaVA view inspection |

### Grounding & correction
| Piece | File | Role |
|---|---|---|
| Grounding | [src/grounding.py](src/grounding.py) | View severities → per-vertex weights via a z-buffer projection |
| Topology repair | [src/refinement/repair.py](src/refinement/repair.py) | Floater removal, vertex merge, degenerate/duplicate face removal, multi-pass hole filling |
| Optimizers | [src/refinement/optimizers.py](src/refinement/optimizers.py) | Anchored-Laplacian refinement with an adaptive denoise→fidelity λ schedule |
| Single-pass optimizer | [src/optimizer.py](src/optimizer.py) | `refine_mesh` + `remove_small_components` |
| Renderer | [src/renderer.py](src/renderer.py) | Multi-view software renderer (Fibonacci/grid cameras) |

### Orchestration
| Piece | File | Role |
|---|---|---|
| Single-pass pipeline + reports | [src/agd_pipeline.py](src/agd_pipeline.py) | CLI: analyse → refine → geometry metrics → per-mesh + batch Markdown reports |
| Iterative loop (v2) | [src/refinement/loop.py](src/refinement/loop.py) | `repair → render → detect → ground → refine` with convergence control, best-iterate tracking, live `on_event` streaming, and a geometry-preservation guard |
| Corrector orchestrator | [scripts/hallucination_free.py](scripts/hallucination_free.py) | Runs the improved loop over a folder → `Hallucination free output/` + `manifest.json` |
| One-command runner | [scripts/run_triposr_agd.ps1](scripts/run_triposr_agd.ps1) | Generate + AGD end-to-end |

### Serving & UI
| Piece | File | Role |
|---|---|---|
| Backend | [server/app.py](server/app.py) | FastAPI: upload → generate (subprocess) → loop, streamed over **Server-Sent Events**; serializes GPU work with a lock |
| Frontend | [frontend/](frontend/) | Vite + React + three.js: drop a photo, watch the pipeline live, compare **original vs. corrected** in 3D with before/after metrics + convergence chart |

### Metrics & reports
[src/geometry_metrics.py](src/geometry_metrics.py) — Chamfer, Hausdorff (HD95),
normal consistency, angular normal error, curvature (Wasserstein-1), roughness,
plus per-view silhouette IoU / SSIM / depth RMSE / edge IoU. Reports are written
per-mesh and as a batch `_SUMMARY.md`.

### Environments (important operational detail)
Two isolated Python envs live at the repo root:
- **`.venv`** (root) — AGD pipeline + FastAPI backend. **CPU-only torch.**
- **`TripoSR/.venv-triposr`** — generation. **CUDA torch (RTX 2050).**

The generation script now **auto-relaunches under the CUDA venv** if started with
the wrong (CPU) Python — see §5.

---

## 4. What's implemented so far

**Working end-to-end:**
- ✅ Three selectable generators (Shap-E default, TripoSR, Tripo3D online).
- ✅ Multi-view software renderer with dense Fibonacci/grid camera scans.
- ✅ Pluggable, max-fused detector suite (consistency / Janus / depth-anomaly / VLM).
- ✅ Projection-based grounding (view severity → per-vertex weights via z-buffer).
- ✅ Topology repair (floaters, holes, degenerate faces, winding/normals).
- ✅ Iterative correction loop with convergence control + best-iterate keeping.
- ✅ **Geometry-preservation guard** — rejects any edit that deletes > 12 % of the
  mesh surface, so the loop can't "correct" a good mesh into rubble.
- ✅ Quantitative metrics + auto-written Markdown reports (per-mesh + batch).
- ✅ Live React + three.js dashboard over SSE (upload → watch → compare).

**Added most recently (this work stream):**
- ✅ **SDF-based interior cleanup** ([shape_e_generate.py](scripts/shape_e_generate.py) `_decode_clean_mesh`) — pulls Shap-E's own signed-distance grid, flood-fills the exterior, and re-extracts a **single watertight outer shell**, dissolving internal shells the view-based loop is blind to. *Measured: 26 components → 1, Euler 16 → 2, verts 128k → 61k, outer surface preserved.* Default-on; `--no-clean-interior` to disable.
- ✅ **GPU auto-hop guard** — generation aborts a silent CPU crawl and relaunches under the CUDA venv (fixes ~10-min CPU runs caused by the CPU-only root `.venv`).
- ✅ **Lazy transmitter load + TF32** — keeps the ~1.8 GB decoder off the GPU during the sampling loop. *Measured: 571 s → 344 s (~40 % faster) at 64 steps on the 4 GB card.*
- ✅ **"Scanning" visual** in the upload panel — sweeping scan line + targeting brackets + tech grid over the image while the generator runs.

---

## 5. Key findings & results

- **TripoSR chair (single-pass):** vertex optimisation cut surface curvature **−43 %**
  but the hallucination score stayed **0.630** — the dominant errors were
  *topological* (genus 8, 2 components), which vertex moves can't fix.
- **TripoSR chair (improved loop):** `loop_score 0.644 → 0.461` (**−28 %**),
  components `15 → 2` — topology repair + refinement reinforcing each other.
- **Shap-E interior (this work):** raw meshes are **not** single-component — they
  carry ~25 internal shells (`26 → 1` components after SDF cleanup).
- **Shap-E on 4 GB GPU:** VRAM saturates and spills to shared RAM, so the GPU is
  only marginally faster than CPU (~8 s/step) until the transmitter is kept
  off-GPU during sampling (→ ~3.8 s/step early). The single biggest remaining
  lever is `--karras-steps` (default 64; 32 ≈ half the time).

---

## 6. Known gaps & limitations

1. **Detection is exterior-only.** Every detector consumes external renders, and
   grounding discards occluded vertices — so *interior* defects are invisible to
   the loop. Currently mitigated only for **Shap-E** (via the SDF cleanup at
   generation); TripoSR/Tripo3D meshes have no equivalent interior fix in the loop.
2. **The geometry guard uses total surface area.** If interior removal ever moves
   *into* the loop, removing a large internal shell would drop total area and be
   wrongly rejected — it would need a *visible/silhouette* area guard instead.
3. **Topology (genus) closing is still a research gap** for hard cases —
   multi-pass hole filling helps but doesn't fully resolve high-genus meshes.
4. **No ground-truth benchmark.** Scores are internal/relative; there's no held-out
   set of GT meshes for absolute Chamfer/F-score evaluation.
5. **The critic is heuristic.** A learned GNN critic is stubbed
   ([src/gnn_train.py](src/gnn_train.py)) but not trained/validated.
6. **Server reloads the model per request.** Each upload spawns a fresh generation
   subprocess that reloads ~4 GB of weights — fine for a demo, slow for throughput.
7. **Two-venv split is a footgun.** The default `python` is the CPU-only root
   `.venv`; the new guard papers over it, but the setup is easy to trip on.

---

## 7. Suggestions to improve (prioritised)

### High value / low effort
- **Expose `--karras-steps` in the UI** (default 32) — the single biggest speed
  lever; let the user trade quality for a ~2× faster generation.
- **Reduce mid-run VRAM spill** — set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  for the generation subprocess; it noticeably reduces fragmentation on the 4 GB card.
- **Generator-agnostic interior detector** — add a **visibility audit** detector:
  accumulate the z-buffer-visible vertex set across all views; vertices *never*
  seen from any camera are interior. This brings the interior fix to TripoSR/Tripo3D
  (which have no SDF), reusing the existing render/grounding infrastructure.

### Medium
- **Persistent generation worker** — a long-lived process that loads Shap-E once
  and serves jobs, instead of a fresh subprocess (and 4 GB reload) per upload.
- **Cross-section "CT-scan" view** — slice the mesh (`mesh.section`) and count
  nested contour loops to detect internal walls; render the slices to drive the
  new FE scanning visual as a literal *internal* scan (great for the demo/thesis).
- **Fix the area guard for interior edits** — switch `_geometry_loss`
  ([loop.py](src/refinement/loop.py)) to a *visible/projected* area measure so that
  future in-loop interior removal isn't self-rejecting.
- **Ground-truth benchmark harness** — a small set of GT meshes + a script
  reporting absolute Chamfer / F-score / normal metrics, for defensible numbers.

### Larger / research
- **SDS-based correction** (already on the roadmap) — image-conditioned Score
  Distillation Sampling with a Zero-1-to-3 teacher to *hallucinate correctly*
  rather than only prune; would address the "generate the true hidden side" problem
  that geometry-only repair can't.
- **Train the GNN critic** on the metrics the heuristic critic approximates, for
  sharper per-vertex localisation.
- **SDF re-extraction as a first-class stage** for any generator that exposes a
  field (or fit an implicit to arbitrary meshes) rather than a Shap-E-only path.

### Engineering hygiene
- **Add tests** — invariants for repair (never increases components), the loop
  (never returns a mesh worse than the guard allows), and detector fusion.
- **Consolidate / document the two-venv setup** — or provide a single launcher that
  always resolves the right interpreter (the guard is a start).

---

*Auto-generated project overview. For setup and exact run commands, see
[README.md](README.md).*
