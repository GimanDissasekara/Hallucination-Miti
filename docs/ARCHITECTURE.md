# AGD — System Architecture

**Adversarial Geometric Distillation for Mitigating Hallucinations in 3D Model Generation**

This document is the as-built architecture reference for the system, plus the
planned changes still outstanding. It is written to be read alongside the code —
every component section names the file that implements it.

- **Status legend:** ✅ built and exercised · ⚠️ built with a known limitation ·
  🔜 planned (see [Implementation_Tasks.md](Implementation_Tasks.md))
- **Companion documents:** [Final_Evaluation.md](reports/Final_Evaluation.md)
  (results), [Critic_Distillation_Flow.md](reports/Critic_Distillation_Flow.md)
  (critic internals), [Chapter_5_Content.md](chapters/Chapter_5_Content.md)
  (thesis design chapter).

---

## 1. What the system does

A generative model turns a single photo into a 3D mesh. That mesh routinely
contains **geometric hallucinations**: structure the generator invented rather
than inferred — floating blobs, through-holes, duplicated fronts (the "Janus"
artifact), and interior shells hidden inside the visible surface.

AGD is a **detect-and-correct layer that runs after generation**. It renders the
mesh from many viewpoints, detects which views look wrong, maps that per-view
evidence back onto specific vertices, and runs a guarded optimisation that edits
only those regions.

The central architectural commitment is a **separation between judging and
editing**:

| Concern | Component | Operates on |
|---|---|---|
| *Is this region geometrically anomalous?* | Critic | Mesh only — no image, no photo |
| *Does this view look wrong?* | Detectors | Rendered images |
| *Which vertices does that implicate?* | Grounding | Fuses both → per-vertex weights |
| *How do I fix it?* | Optimizers | Vertex positions |
| *Did I make it worse?* | Guard | Mesh before vs. after |

> **Terminology note.** "Adversarial" here denotes the *critic-versus-refinement
> feedback loop* — a critic scores, refinement responds, repeat. It is **not**
> GAN-style min-max training: the GNN critic is trained by regression against
> the heuristic critic's output, not against a generator. This distinction is
> load-bearing and must be stated explicitly in the thesis.

---

## 2. Layered view

```mermaid
graph TB
    subgraph L1["Presentation — React + Vite"]
        UI["UploadPanel · MeshViewer · LiveProgress<br/>MetricsPanel · TopologyChart · PipelineFlow"]
    end
    subgraph L2["API / Orchestration — FastAPI"]
        API["server/app.py<br/>Job model · SSE event stream · GEN_LOCK"]
    end
    subgraph L3["Generation"]
        GEN["Shap-E (local, CUDA venv)<br/>Tripo3D (online API)"]
        GATE["Quality gate<br/>re-roll bad samples"]
    end
    subgraph L4["Correction — the research contribution"]
        LOOP["refinement/loop.py<br/>repair → render → detect → ground → refine → guard"]
    end
    subgraph L5["Analysis"]
        EVAL["discriminator · geometry_metrics<br/>ablation · gt_recovery_benchmark"]
    end
    UI -->|"POST /api/jobs"| API
    API --> GEN --> GATE --> LOOP --> EVAL
    API -.->|"SSE: stage events"| UI
    LOOP -.->|"on_event callback"| API
```

Each layer depends only on the layer below it. The correction layer has **no
knowledge of the web server** — it communicates progress through an optional
`on_event` callback ([loop.py:439-445](../src/refinement/loop.py#L439-L445))
whose exceptions are swallowed, so a flaky listener can never break refinement.
This is what lets the identical loop run under the server, the CLI, the
ablation harness, and the benchmark.

---

## 3. End-to-end runtime flow

```mermaid
sequenceDiagram
    participant U as Browser
    participant A as FastAPI
    participant G as Generator
    participant L as Correction loop
    U->>A: POST /api/jobs (photo + options)
    A->>U: job_id
    U->>A: GET /events (SSE, held open)
    A->>G: subprocess in CUDA venv (under GEN_LOCK)
    G-->>A: mesh.obj
    A->>A: quality gate — score, re-roll if too bad
    A-->>U: "generated" (vertex/face counts, mesh URL)
    loop each outer iteration
        A->>L: run_refinement_loop(mesh, config, optimizer, critic)
        L-->>A: on_event(repair / render / detect / iteration)
        A-->>U: SSE stage event
    end
    L-->>A: best mesh + history + metrics
    A-->>U: "done" (record, original + corrected URLs)
```

### 3.1 Generation quality gate ✅

Implemented at [app.py:73-89](../server/app.py#L73-L89) and
[`_generate_gated`](../server/app.py#L309).

The architectural rationale is stated in the code and is worth repeating,
because it defines the boundary of what correction can claim: *the refinement
loop can clean up a mesh; it cannot rescue one.* Vertex smoothing cannot change
topology, and even volumetric re-extraction only rebuilds the shape that is
actually present. If a diffusion sample came out as a blob that does not
resemble the photo, **re-rolling the seed is both cheaper and far more likely to
help than refining garbage.**

- Threshold `GATE_MAX_SCORE = 0.45`, calibrated on a synthetic damage series: a
  box with 12% of faces removed plus floaters scores 0.38 and is **kept** (the
  repair stage handles that); 25% removed scores 0.49 and is **re-rolled**.
- Up to `GATE_MAX_ATTEMPTS = 3`; the least-bad sample is used if none pass.
- **Local generators only** — Tripo3D has no seed to re-roll and each call costs
  account credits.

---

## 4. The correction loop — core architecture

[`run_refinement_loop`](../src/refinement/loop.py#L412) is the heart of the
system. Six stages per outer iteration:

```mermaid
graph LR
    M["Mesh"] --> S1["1· Repair<br/>topology"]
    S1 --> S2["2· Render<br/>N views"]
    S2 --> S3["3· Detect<br/>per-view severity"]
    S3 --> S4["4· Ground<br/>→ per-vertex weights"]
    S4 --> S5["5· Refine<br/>weighted optimisation"]
    S5 --> S6["6· Score + guard"]
    S6 -->|"accepted"| M
    S6 -->|"rejected"| RB["rollback +<br/>halve step size"]
    RB --> M
```

### Stage 1 — Topology repair ✅
[`repair_topology`](../src/refinement/repair.py#L510) ·
config at [loop.py:130-144](../src/refinement/loop.py#L130-L144)

This stage exists because of a hard mathematical fact that shaped the whole
design: **vertex movement cannot change component count or genus.** Smoothing
alone provably cannot fix a floater or a through-hole, which is why v1 of this
system produced scores that never moved. Structural defects must be corrected
structurally, and *before* geometric refinement runs.

Sub-stages, in order:

1. **Volumetric re-extraction** (`voxel_repair`, [repair.py:138](../src/refinement/repair.py#L138))
   — voxelise the surface, morphologically close, flood-fill to a solid, carve
   with the photo's silhouette if available, then re-extract one watertight
   outer shell via marching cubes. This is the only mechanism that removes
   **interior shells**, which the render-based detectors are structurally blind
   to (a hidden shell casts no silhouette).
   - It is a *rewrite, not an edit*, so it is sanity-checked: a result whose
     area ratio falls outside `[0.4, 2.5]` is rejected as a failed re-extraction
     (typically voxel resolution too coarse for a thin-walled object).
2. **Floater removal** — drop components below `min_face_fraction`, always
   keeping the largest.
3. **Hole filling** — off by default on already-clean meshes, to avoid closing
   legitimate openings.

By default `repair_every = 0`, meaning **repair runs once, at iteration 0**.

### Stage 2 — Multi-view rendering ✅
[`render_views`](../src/renderer.py)

A **pure-numpy software rasteriser** — no GPU, no display server, no OpenGL
context. This was a deployment decision, not a performance one: it makes the
loop runnable headless anywhere, including inside the evaluation harness on a
machine with the GPU already occupied by the generator.

Per camera it emits RGB (Phong-shaded), perspective-correct depth, silhouette,
normal, and edge buffers. Cameras are sampled by **Fibonacci sphere** (uniform)
or an azimuth/elevation grid.

> Note the separate differentiable renderer in
> [diffrender.py](../src/refinement/diffrender.py) — see §5.4. The two are not
> interchangeable: this one is fast and non-differentiable, that one is slow and
> differentiable.

### Stage 3 — Detection ✅
[detectors.py](../src/refinement/detectors.py)

Detectors implement a single `ViewDetector` protocol — *views in, per-view
severities in [0,1] out* — and are **max-fused** by
[`fuse_detections`](../src/refinement/detectors.py). Because they are
independent and individually toggleable, an ablation ("no VLM", "no Janus
check") is a one-line config change rather than a code branch.

| Detector | Signal | Catches |
|---|---|---|
| `ConsistencyDetector` | Angularly-weighted all-pairs appearance disagreement | General inconsistency; makes dense scans contribute |
| `JanusDetector` | Mirrored opposite-view similarity | Duplicated-front artifact |
| `DepthAnomalyDetector` | Internal depth-tear density + silhouette fragmentation | Floating geometry |
| `ImageReferenceDetector` | CLIP similarity vs. **the input photo** | Drift from the actual target |
| `VLMDetector` | Local LLaVA-v1.6 view inspection | Semantic implausibility |

`ImageReferenceDetector` is architecturally distinct: every other detector
checks the mesh's *self*-consistency, and a mesh can be perfectly
self-consistent while being wrong. It is the only one that consults the target.
Because it is a whole-image signal with no per-vertex locality, it deliberately
**does not contribute to `fused_scores`**; its status is surfaced separately for
the UI ([loop.py:629-649](../src/refinement/loop.py#L629-L649)).

### Stage 4 — Grounding: views → vertices ✅
[grounding.py](../src/grounding.py)

This is the fusion point of the architecture, and the place where the proposal's
description most needs correcting: **the critic does not consume LMM feedback.**
The critic scores geometry independently; grounding is what combines the two.

```mermaid
graph LR
    C["Critic<br/>per-vertex geometric score"] --> BRW["build_region_weights"]
    D["Detectors<br/>per-view severity"] --> PROJ["project_view_scores_to_vertices<br/>(z-buffer visibility test)"]
    PROJ --> BRW
    BRW --> W["per-vertex weights ∈ [min_weight, max_weight]"]
```

- **Projection grounding** ([grounding.py:66](../src/grounding.py#L66)) splats
  each view's severity onto the vertices that view can actually *see*, via a
  z-buffer test — so a dense 36- or 100-view scan yields real spatial
  localisation rather than a global scalar.
- [`build_region_weights`](../src/grounding.py#L26) takes the top
  `top_fraction` of critic scores, dilates by `expand_hops` graph hops, and maps
  everything into `[min_weight, max_weight]`, taking the elementwise max against
  the projected detector bias.

### Stage 5 — Refinement ✅
[optimizers.py](../src/refinement/optimizers.py)

Optimizers implement `MeshOptimizer` — `reset(mesh)` once, then
`step(mesh, weights, outer_iter)` per iteration — and compose:

| Optimizer | Signal | Notes |
|---|---|---|
| `AnchoredLaplacianOptimizer` | Smoothness + anchor to original | Cotangent or uniform; adaptive λ schedule; hard displacement clamp |
| `ClipGuidedOptimizer` | CLIP loss + **differentiable silhouette loss** vs. photo | The silhouette term does the real shape work; CLIP alone barely moves geometry |
| `SDSOptimizer` | Frozen SD-1.5 diffusion prior | "Look like a real object" in general, not like this photo |
| `TaubinOptimizer` | Shrink-free smoothing | Baseline smoother |
| `CompositeOptimizer` | Chains the above | Server default: SDS → CLIP → Laplacian |

Two design details that took real work to get right:

- **Displacement conditioning, not gradient conditioning**
  ([optimizers.py:39-88](../src/refinement/optimizers.py#L39-L88)). Adam's
  per-coordinate normalisation makes early steps essentially `lr · sign(grad)`,
  so every coordinate moves the same distance in whatever direction a noisy
  render gradient pointed — crumpling the surface into fuzz *and* defeating any
  conditioning applied to the gradient beforehand. Conditioning the resulting
  **displacement** instead exploits that sign structure: coherent regional
  movement survives, per-vertex jitter cancels.
- **Normal projection.** Tangential drift cannot change the silhouette — the
  only thing the image losses observe — so it can only slide vertices around and
  degrade the triangulation. Keeping just the in/out component removes that
  entire failure mode.

### Stage 6 — Scoring and the geometry-preservation guard ✅⚠️

The combined objective ([loop.py:707-715](../src/refinement/loop.py#L707-L715)):

```
combined = (1 − severity_weight) · loop_score
         +       severity_weight · mean_view_severity
         +      fidelity_weight  · fidelity_penalty(area_loss, area_growth)
```

`loop_score` ([`compute_loop_metrics`](../src/refinement/loop.py#L202)) blends
component count, genus, spectral irregularity, and face-quality penalty — all
computed on the full mesh, deterministically, and (unlike the discriminator's
subsampled spectral metrics) *position-sensitive*, so it responds to geometric
refinement rather than only to topology edits.

**The guard is the safety property of the whole system.** Without it the score
*rewards* fewer components and lower genus — so `keep_best` would happily select
the most-destroyed iteration, and a mesh of a flower would converge to a mesh of
a stick. Its mechanics:

| Element | Value | Purpose |
|---|---|---|
| Loss reference | Area of a lightly smoothed copy | Raw area over-counts by however much noise the mesh has; denoising alone would read as destruction |
| Growth reference | Raw surface area | Crumpling into fuzz multiplies area |
| `max_geometry_loss` | 0.12 | Hard disqualification — deleted real structure |
| `max_geometry_growth` | 0.15 | Hard disqualification — crumpled into noise |
| `geometry_tolerance` | 0.02 | Dead-band on the *soft* penalty only |
| Baseline seeding | iter 0, `best_iteration = -1` | An edit is kept only if it beats **doing nothing** |

Three properties follow, and together they are what lets the system claim it is
safe to run unattended:

1. **It is symmetric.** A one-sided loss check would wave through high-frequency
   crumpling, which inflates area while visibly destroying the mesh.
2. **It is re-baselined after repair**
   ([loop.py:547-565](../src/refinement/loop.py#L547-L565)). Repair legitimately
   removes area — that is its job — and charging that against the optimizer
   would block every subsequent edit.
3. **It rolls back rather than compounding**
   ([loop.py:499-512](../src/refinement/loop.py#L499-L512)). A rejected edit
   returns to the last good state and **halves the guidance step size**; the
   backoff is monotone, never increased mid-run. Before this existed, a
   12-iteration run exploded surface area from 31% to 71% and early-stopped at
   iteration 2.

> ⚠️ **Known limitation.** The guard measures *total surface area*, which counts
> interior shells. A future fix that legitimately deletes an internal shell would
> register as destruction and be wrongly blocked. This is why **T3 must land
> before any further in-loop interior editing** — see
> [Implementation_Tasks.md](Implementation_Tasks.md).

---

## 5. Component reference

### 5.1 Critic — geometry-only scoring ✅⚠️
[critic.py](../src/critic.py) · trained by [gnn_train.py](../src/gnn_train.py)

Both critics consume the **same four per-vertex features**, so they are directly
comparable and the GNN's contribution is isolated to *how it combines* them:

| # | Feature | Detects |
|---|---|---|
| 1 | Degree anomaly (valence z-score) | Irregular connectivity |
| 2 | Edge-length anomaly (z-score) | Stretched / collapsed neighbourhoods |
| 3 | Curvature anomaly (normal vs. mean neighbour normal) | Spikes, creases, self-intersecting sheets |
| 4 | Floater score (component size) | Floating-blob hallucinations |

- **`HeuristicCritic`** — fixed linear blend, weights `0.15 / 0.15 / 0.35 / 0.35`.
- **`GnnCritic`** — two `GCNConv` layers (hidden 16) + sigmoid, so a vertex's
  score depends on its neighbours' raw signals. This gives spatially coherent
  localisation: a whole hallucinated blob scores together instead of yielding
  independent per-vertex verdicts.

> ⚠️ The GNN is trained by **MSE regression against the heuristic's output**
> ([gnn_train.py:99](../src/gnn_train.py#L99)) — validated at Pearson r ≈ 0.94.
> It is therefore *capped by the heuristic it distils from* and cannot exceed it.
> 🔜 T4 replaces this with real per-vertex labels from synthetic corruption.

### 5.2 Discriminator — mesh-level scoring ✅
[discriminator.py](../src/discriminator.py)

Distinct from the critic: the **critic is per-vertex** (drives *where* to edit),
the **discriminator is per-mesh** (drives accept/reject and reporting).
Computes topological invariants (Euler characteristic, genus, Betti-0), spectral
signatures (combinatorial and cotangent Laplacian eigenvalue variance, Fiedler
value), and face-quality metrics into a composite score in [0,1]. Also backs the
generation quality gate.

### 5.3 View consistency primitives ✅
[view_consistency.py](../src/view_consistency.py)

The signal-processing layer the detectors are built on: all-pairs angularly
weighted consistency, Janus (mirrored opposite-view) scoring, depth-discontinuity
density, silhouette fragmentation. Kept separate from `detectors.py` so the
detection *policy* (what counts as anomalous, how signals fuse) is independent of
the *measurements*.

### 5.4 Differentiable renderer ✅
[diffrender.py](../src/refinement/diffrender.py)

Pure PyTorch — **no compiled extensions**, because the target machine has a 4 GB
GPU and no C++/CUDA toolchain, ruling out nvdiffrast and pytorch3d entirely.

- **SoftRas-style soft coverage**: per-pixel soft triangle membership via a
  sigmoid of signed distance to the nearest edge, so silhouette and occlusion
  gradients exist at all (a hard z-buffer is non-differentiable exactly at the
  boundaries that matter).
- **Pixel chunking**: the `pixels × faces` interaction tensor is the memory
  bottleneck, so pixels are processed in chunks — peak memory is bounded by
  `chunk × F` regardless of image resolution, fitting the ~0.86 GB left after
  the diffusion teacher is resident.

### 5.5 Image guidance ✅
[clip_guidance.py](../src/clip_guidance.py) · [sds_guidance.py](../src/sds_guidance.py)

One CLIP encoder serves both a **detector** (non-differentiable, flags drift) and
an **optimizer** (differentiable, corrects it), sharing `encode_image` so that a
reported "0.8 similarity" and the loss being descended mean the same thing.

The two guidance signals are complementary rather than redundant: **CLIP says
"closer to *this* photo"; SDS says "more like a real thing."**

> ⚠️ SDS uses a **fixed generic text prompt**, not image-conditioned SDS.
> Image-conditioned teachers (Zero-1-to-3) need a non-standard UNet with extra
> pose/image conditioning channels and have no native pipeline in the installed
> diffusers version. Documented scope reduction, not an oversight.

### 5.6 LMM detector ✅
[lmm_detector.py](../src/lmm_detector.py)

LLaVA-v1.6-Mistral-7B, **Q4 GGUF on CPU** via `llama-cpp-python` (~4.4 GB) —
selected because the 4 GB GPU is fully occupied by generation and SDS.
`create_detector()` dispatches backend by file type, so the HF/GPU path remains
available on better hardware. Subsamples views to bound cost.

> ⚠️ `llama-cpp-python` is **pinned**: wheels 0.3.24+ are AVX512-built and crash
> (`0xc000001d`) on the AVX2-only host CPU. This failed *silently at model load*
> — the pin comment in `requirements.txt` must not be removed.

---

## 6. Key interfaces

Three protocols carry the extensibility of the system. All live-code paths
depend on these rather than on concrete classes.

```python
class ViewDetector(Protocol):        # refinement/detectors.py
    name: str
    def detect(self, ctx: DetectionContext) -> DetectionResult: ...

class MeshOptimizer(Protocol):       # refinement/optimizers.py
    def reset(self, mesh) -> None: ...
    def step(self, mesh, weights: np.ndarray, outer_iter: int) -> trimesh.Trimesh: ...
    # optional: scale_steps(factor) — lets the loop back off after a rejected edit

class Critic:                        # critic.py
    def score(self, mesh) -> np.ndarray: ...   # (V,) in [0, 1]
```

**Extension points:**

| To add… | Do this | Nothing else changes because… |
|---|---|---|
| A detector | Implement `ViewDetector`, append to the list | Fusion is max over a list |
| An optimizer | Implement `MeshOptimizer`, wrap in `CompositeOptimizer` | The loop only calls `reset`/`step` |
| A critic | Expose `.score(mesh) -> (V,)` | Grounding consumes an array, not a class |
| A generator | Add to `GEN_SCRIPTS`; mark online if applicable | The loop never sees the generator |

---

## 7. Process and environment architecture

```mermaid
graph TB
    subgraph P1["Server process — root .venv"]
        FA["FastAPI + correction loop<br/>CLIP · SDS · CPU LLaVA · online generators"]
    end
    subgraph P2["Subprocess — TripoSR/.venv-triposr"]
        SE["Shap-E generation (CUDA)"]
    end
    FA -->|"subprocess, under GEN_LOCK"| SE
    FA -->|"HTTPS, no lock"| T3["Tripo3D API"]
```

- **Two virtual environments.** The root `.venv` runs the server, correction
  loop, evaluation, and CUDA torch + diffusers for CLIP/SDS. `TripoSR/.venv-triposr`
  is generation-only — **the folder name is a historical leftover**; it now hosts
  Shap-E, and TripoSR is no longer a selectable generator.
- **Always use the project venvs.** A bare `python`/`pip` invocation previously
  hit system Python and broke CLIP/SDS *silently*.
- **`GEN_LOCK`** ([app.py:124-127](../server/app.py#L124-L127)) serialises GPU
  generation: two concurrent image→3D runs each need ~2.7 GB on a 4 GB card and
  thrash via memory paging, so **neither finishes**. Jobs queue instead of
  competing. Online generators skip the lock — they use no local GPU.
- **Subprocess isolation** also means a generator crash (CUDA OOM, driver fault)
  surfaces as a non-zero exit code rather than taking down the server.

---

## 8. Evaluation architecture

Evaluation drives the **same** `run_refinement_loop` the server uses. This is
deliberate and was not always true: an earlier ablation harness drove a
single-pass `refine_mesh()` that the project no longer used, and consequently
reported `score_delta = 0.0` on every row — it was measuring dead code.

| Harness | Design | Reports |
|---|---|---|
| [gt_recovery_benchmark.py](../scripts/gt_recovery_benchmark.py) — **Exp A** | ModelNet10 → solidified watertight GT → synthetic corruption → repair | Chamfer / Hausdorff / normal consistency **to ground truth** |
| [ablation.py](../src/ablation.py) — **Exp B** | Real Shap-E meshes, cumulative conditions | Topology only (components, genus, watertight) — no GT exists |
| [lmm_detection_study.py](../scripts/lmm_detection_study.py) | LMM vs. geometric detector agreement | Where the LMM misses known geometric defects |
| [hallucination_free.py](../scripts/hallucination_free.py) | Headless CLI mirroring the server | End-to-end single mesh |

**Two traps the design explicitly avoids**, both documented in
[Final_Evaluation.md](reports/Final_Evaluation.md) §1:

1. **Circularity** — the loop optimises its own score, so that score cannot be
   the headline result. Exp A's distance-to-independent-GT is.
2. **Distance-to-input as quality** — this metric *rewards not changing the
   mesh*, and is actively misleading for the voxel condition, which produces
   entirely new vertices by design. Hence Exp B reports topology only.

---

## 9. Architectural decisions and their drivers

Nearly every significant decision traces to one of three constraints. Stating
them as a chain is what turns a list of workarounds into a defensible
methodology.

| Constraint | Decision | Consequence |
|---|---|---|
| **4 GB VRAM** (RTX 2050 vs. proposal's 24 GB) | Shap-E instead of Threestudio SDS generation | Image→3D instead of text→3D; hallucinations still arise (hidden-side invention), so the research question is unchanged |
| 4 GB VRAM | LLaVA Q4 GGUF on **CPU** | Same model family, feasible footprint; slower, so views are subsampled |
| 4 GB VRAM | `GEN_LOCK` serialising generation | Jobs queue rather than thrash |
| **No C++/CUDA toolchain** | Pure-PyTorch `diffrender` | No nvdiffrast/pytorch3d; soft rasterisation + pixel chunking instead |
| No GPU guaranteed at eval time | Pure-numpy software rasteriser | Headless rendering anywhere |
| **Topology is unreachable by smoothing** | Separate repair stage before refinement | The single most important structural decision in the system |
| Score rewards destruction | Geometry-preservation guard + baseline seeding | Loop can never return worse than its input |
| Render-based detection is interior-blind | Volumetric re-extraction | The only path to interior-shell removal |
| Photo available at inference | CLIP + silhouette grounding | Correction has a *target*, not just a smoothness prior |

**Accepted deviations from the proposal** — all hardware-driven, all deliberate:
Shap-E/Tripo3D for Threestudio SDS; single-photo input (the proposal's own
architecture section already accepts "text/single-image", so this is not a scope
cut); quantised CPU LLaVA; ModelNet10 for Objaverse/GSO (⚠️ see T9 — this one is
currently *unrecorded*, and the two project documents disagree); critic-regressor
for GAN-style adversarial training.

---

## 10. Known architectural debt

Full detail and acceptance criteria in
[Implementation_Tasks.md](Implementation_Tasks.md).

| ID | Debt | Architectural impact |
|---|---|---|
| **T6** | Test suite has **zero assertions**; prints "All tests passed" unconditionally, and covers none of the loop/repair/critic modules | No regression detection anywhere — every other task's safety net |
| **T1** | Cotangent weights have no upper clamp; a sliver triangle can emit a weight ~1e12 | Reproducible multi-hour hang on one mesh |
| **T3** | Guard measures total surface area, not visible/silhouette area | **Blocks** further interior-editing work |
| **T4** | GNN capped by the heuristic it distils from | Limits the learned-critic contribution |
| **T2** | No "no weighting, no repair" ablation condition | Objective 4's baseline comparison is weaker than it needs to be |
| **T7** | 2.4 GB torch wheel committed to git (pack: 2.81 GiB) | Repo impractical to clone or submit |
| **T5** | Volumetric repair evidenced on Shap-E + synthetic corruption only | Generator-agnosticism unevidenced (not disproven) |
| **T9** | GSO promised as headline evidence, ModelNet10 silently used | Documents disagree; §2.4 method-overlap caveat stands unaddressed |

### Planned architecture after the outstanding tasks 🔜

```mermaid
graph LR
    subgraph NOW["As built"]
        G1["Guard: total surface area"]
        C1["Critic: distilled from heuristic"]
        T1["Tests: no assertions"]
    end
    subgraph NEXT["Target"]
        G2["Guard: silhouette + total<br/>(disqualify on either)"]
        C2["Critic: trained on<br/>per-vertex corruption labels"]
        T2["pytest suite covering<br/>loop · repair · guard · critic"]
    end
    G1 -->|T3| G2
    C1 -->|T4| C2
    T1 -->|T6| T2
```

None of these change the layering, the three protocols, or the six-stage loop —
they harden existing components in place. The extension points in §6 are stable.

---

## 11. Repository map

```
src/
  refinement/          ← the correction loop and everything only it uses
    loop.py            ← run_refinement_loop: the 6 stages + guard
    repair.py          ← topology repair, volumetric re-extraction, visual hull
    detectors.py       ← ViewDetector implementations + fusion
    optimizers.py      ← MeshOptimizer implementations + composition
    diffrender.py      ← differentiable soft rasteriser (CLIP/SDS gradients)
    cli.py             ← headless entry point
  critic.py            ← per-vertex scoring (heuristic + GNN)
  discriminator.py     ← per-mesh scoring (topology + spectral + quality)
  grounding.py         ← views → vertices; critic + detector fusion
  renderer.py          ← numpy software rasteriser (non-differentiable)
  view_consistency.py  ← detection primitives
  clip_guidance.py     ← shared CLIP encoder (detector + optimizer)
  sds_guidance.py      ← frozen SD-1.5 diffusion teacher
  lmm_detector.py      ← LLaVA backends
  geometry_metrics.py  ← CD / HD95 / NCS / IoU / SSIM / curvature W1
  optimizer.py         ← Laplacian primitives (cotangent weights, floater removal)
  gnn_train.py         ← GNN critic training
  ablation.py          ← Experiment B
server/app.py          ← FastAPI, jobs, SSE, quality gate, GEN_LOCK
frontend/src/          ← React UI
scripts/               ← generation, benchmarks, report/figure generation
docs/                  ← this file, tasks, chapters, evaluation reports
tests/                 ← ⚠️ see T6
```

---

## 12. Verifying this document

Architecture documents drift. Before relying on any specific claim here:

- Line references were accurate at the time of writing — re-locate rather than
  assume if the code has moved.
- Defaults quoted in §4 come from `RefinementLoopConfig`
  ([loop.py:87-175](../src/refinement/loop.py#L87-L175)); the server overrides
  several of them in [`_correct`](../server/app.py#L454). **Where they disagree,
  the server is what actually ran** for any result in `Final_Evaluation.md`.
- The ⚠️ and 🔜 markers are the honest state as of this writing. If a task from
  §10 has landed, update both this file and the task file — leaving them
  disagreeing is exactly the failure mode T9 records.
