# GNN Critic — Implementation & Finetuning Guide

> **Status:** implemented and trained (2026-07-03). Checkpoint `gnn_critic.pt`,
> validation report `gnn_critic_report.json` (val MAE = 0.024, mean Pearson
> r = 0.94 vs. the heuristic critic on 3 held-out meshes).
>
> **One-line mental model:** the GNN critic is a *distilled, graph-aware
> version of the heuristic critic* — same four per-vertex anomaly features,
> but combined through learned message-passing instead of a fixed weighted
> sum, so whole anomalous **regions** score together instead of isolated
> vertices ("sharper per-vertex localisation").

---

## 1. Why a GNN critic at all

The heuristic critic (`HeuristicCritic` in [src/critic.py](../../src/critic.py))
scores each vertex **independently**:

```
score(v) = (0.15·degree + 0.15·edge_len + 0.35·curvature + 0.35·floater) / Σw
```

That fixed linear blend has two limitations:

1. **No spatial context** — a vertex is judged only on its own features. A
   hallucinated blob whose *interior* vertices look locally normal (only the
   rim has high curvature) gets a fragmented, speckled score map.
2. **No non-linearity** — the weights are hand-set constants; feature
   interactions (e.g. "high edge-length *and* small component") can't be
   expressed.

The GNN critic (`GnnCritic`) fixes both: two rounds of graph convolution mean
each vertex's score also depends on its 1- and 2-ring neighbours' raw
features, and the learned layers replace the hand-set blend. The result is a
spatially coherent anomaly map — the whole blob lights up together — which is
exactly what Stage 4 (grounding) needs before Stage 5 moves vertices.

**Why train it on the heuristic critic's output?** There is no ground-truth
per-vertex hallucination mask for our meshes. The heuristic score is the only
available supervision, so the GNN is trained by **regression (MSE) against
the heuristic critic's continuous score** — a distillation setup. The value
added is not "different signal" but a *better combination* of the same
signal: non-linear + neighbour-aware.

---

## 2. File map

| File | Role |
|---|---|
| [src/critic.py](../../src/critic.py) | `compute_vertex_features()` (single source of truth for the 4 features), `HeuristicCritic`, `GnnCritic`, `_SimpleGCN`, `build_critic()`, `build_edge_index()` |
| [src/gnn_train.py](../../src/gnn_train.py) | Training script: loads meshes, computes heuristic pseudo-targets, trains, checkpoints best-val, writes validation report |
| `gnn_critic.pt` | Trained checkpoint (nested state-dict: `{"conv1": …, "conv2": …}`) |
| `gnn_critic_report.json` | Training config, per-epoch history, per-mesh val/train MSE/MAE/Pearson-r — **check this before trusting any checkpoint** |
| [src/ablation.py](../../src/ablation.py) | `gnn_6v` condition — end-to-end A/B of GNN vs. heuristic critic in the real loop |
| [src/agd_pipeline.py](../../src/agd_pipeline.py), [src/refinement/cli.py](../../src/refinement/cli.py) | Consumers: `build_critic(CriticConfig(use_gnn=…, gnn_checkpoint=…))` |

---

## 3. Input features (shared evidence)

Both critics consume the exact same `(V, 4)` feature matrix from
`compute_vertex_features(mesh)` — columns follow `FEATURE_NAMES = ("degree",
"edge_length", "curvature", "component")`, each already normalised to [0, 1]:

| # | Feature | What it catches | How it's computed |
|---|---|---|---|
| 1 | Degree anomaly | irregular valence / bad connectivity | `sigmoid(|zscore(vertex_degree)|)` |
| 2 | Edge-length anomaly | stretched / collapsed neighbourhoods | `sigmoid(|zscore(mean incident edge length)|)` (vectorised scatter-add) |
| 3 | Curvature anomaly | spikes, folds, interpenetrating sheets | `clip(1 − cos(nᵢ, mean 1-ring neighbour normal), 0, 1)` |
| 4 | Floater / component | disconnected hallucinated blobs | `1 − (component size / largest component size)` via `scipy.sparse.csgraph` |

**Design rule:** any new feature goes into `compute_vertex_features()` *only*
(and `FEATURE_NAMES` / `NUM_VERTEX_FEATURES` update with it). Both critics
pick it up automatically — the GNN's input dimension is tied to
`NUM_VERTEX_FEATURES`. This is what prevents a repeat of the original bug
where the GNN silently saw only 2 of the 4 features.

The graph structure comes from `build_edge_index(mesh)`: the mesh's unique
edges duplicated in both directions, shape `(2, 2E)` — the standard PyTorch
Geometric `edge_index` format.

---

## 4. Architecture

`_SimpleGCN` — deliberately tiny (the *target function* is a smoothed linear
blend, so capacity needs are modest, and it must run on CPU inside the loop):

```
x (V, 4) ──► GCNConv(4 → 16) ──► ReLU ──► GCNConv(16 → 1) ──► sigmoid ──► score (V,) ∈ [0,1]
```

- **2 layers ⇒ 2-hop receptive field.** Each vertex's score depends on
  features up to 2 edges away. That is the "spatial coherence" mechanism.
- **Sigmoid at the output** keeps the score in [0, 1], matching the heuristic
  target range (the sigmoid lives in `GnnCritic.score()` / the training loop,
  not inside `_SimpleGCN.__call__`).
- **Checkpoint format:** `state_dict()` returns
  `{"conv1": <sub-state>, "conv2": <sub-state>}`. `load_state_dict()` checks
  `"conv1" in state` — a flat state-dict (the old, broken committed format)
  is **silently ignored**, leaving random weights. See §9 (pitfalls).

`build_critic(config)` falls back to `HeuristicCritic` if `GnnCritic`
construction raises (e.g. torch-geometric missing) — also silent; see §9.

---

## 5. Training procedure (distillation)

Implemented in [src/gnn_train.py](../../src/gnn_train.py):

1. **Collect meshes** — recursed from `--input-dir` folders (default
   `3d_samples/` + `generated_meshes/`; `.obj/.ply/.stl`). Scenes are
   concatenated into a single mesh.
2. **Filter** — meshes with more than `--max-vertices` (default 100 000) are
   skipped: training is CPU-only and a GCN pass over a million-vertex graph
   isn't worth one extra example (e.g. `Bearded_guy.ply` is skipped).
3. **Pseudo-label** — `HeuristicCritic().score(mesh)` produces the continuous
   per-vertex target. No binarisation — magnitude is signal (the original
   stub binarised at 0.7 with BCE and threw magnitude away; that was a bug).
4. **Split per-mesh, not per-vertex** — `--val-fraction` (default 0.25) of
   *meshes* are held out. A per-vertex split would leak each mesh's own
   geometry between train and val and inflate the metrics.
5. **Train** — Adam (`--lr 1e-3`), `MSELoss` on `sigmoid(model(x, edge_index))`
   vs. the heuristic score, batch size 1 mesh, `--epochs` (300 used for the
   current checkpoint; ~0.4 s/epoch on this corpus).
6. **Checkpoint best-val** — the state with the lowest validation MSE is what
   gets saved, not the last epoch.
7. **Report** — `gnn_critic_report.json` with full config, per-epoch history,
   and per-mesh MSE/MAE/Pearson-r on both splits.

### Commands

Always use the project venv (never bare `python` — see the environment rules):

```powershell
# Train / retrain (from repo root)
.\.venv\Scripts\python.exe src\gnn_train.py --input-dir 3d_samples generated_meshes --epochs 300

# End-to-end sanity check in the real loop (GNN vs. heuristic ablation)
.\.venv\Scripts\python.exe src\ablation.py --input-dir 3d_samples --meshes Mr_Bean.obj --gnn-checkpoint gnn_critic.pt
```

---

## 6. Reading the validation report

Open `gnn_critic_report.json` after every training run. What to look for:

| Field | Healthy signal | Current (2026-07-03 run) |
|---|---|---|
| `best_val_mse` | ≲ 1e-3 | 9.25e-4 |
| `history` | val MSE decreasing, no divergence from train MSE (overfit) | monotone ↓ over 300 epochs, train/val track each other |
| `val_detail[].mae` | ≲ 0.03 (score is in [0,1]) | 0.020–0.033 |
| `val_detail[].pearson_r` | > 0.85 on meshes *with* anomalies | 0.87–0.98 |

**The Pearson-r caveat (important):** meshes with a near-uniform heuristic
score — smooth, anomaly-free meshes like `bunny.ply` / `horse.ply` (heuristic
std ≈ 0.03) — show low or even *negative* Pearson r despite low MSE. The GNN
correctly converges near the mean and correlation is a fragile metric when
there is almost no variance to correlate. **Judge such meshes by MAE/MSE, not
r.** Aggregate validation is strong; per-mesh correlation is only meaningful
on "interesting" (anomalous) meshes. This is disclosed in the report, not
hidden — don't "fix" it by removing smooth meshes from validation, they are
the negative controls.

---

## 7. Finetuning knobs

### CLI-level (no code change)

| Flag | Default | When to change |
|---|---|---|
| `--epochs` | 60 (300 used for the shipped checkpoint) | Raise until val MSE plateaus; training is ~0.4 s/epoch, so 300 costs ~2 min — cheap. |
| `--lr` | 1e-3 | Halve if val loss oscillates; raise to 3e-3 for quick experiments. |
| `--val-fraction` | 0.25 | Raise if you add many meshes; never let val drop below 2–3 meshes. |
| `--max-vertices` | 100 000 | Raise only if you accept the CPU cost (cost grows ~linearly with edges). |
| `--input-dir` | `3d_samples generated_meshes` | **Add every new mesh source** (new generators, new samples) — the corpus is the main lever, see below. |
| `--seed` | 42 | Change to test split-sensitivity: retrain with 2–3 seeds; val MAE should be stable (±0.01). |

### Code-level

| Change | Where | Notes |
|---|---|---|
| Hidden width | `_SimpleGCN(hidden_channels=16)` | 32/64 buys non-linearity capacity; watch for overfit on a 9-mesh corpus (val curve in the report). |
| Depth (receptive field) | add a `conv` layer in `_SimpleGCN` | 3 layers = 3-hop context. Update `state_dict`/`load_state_dict` symmetrically **and keep backward-compat or version the checkpoint**. |
| New input features | `compute_vertex_features()` + `FEATURE_NAMES` | Candidates: dihedral-angle variance, local thickness / SDF-sign flips, self-intersection flags. Both critics inherit them; **retrain mandatory** (input dim changes → old checkpoint is invalid). |
| Target definition | `_load_examples()` in gnn_train.py | E.g. blend heuristic score with fused view-detector severity for a multi-view-aware target. |
| Operator type | swap `GCNConv` for `SAGEConv`/`GATConv` | Attention (GAT) lets the model weight *which* neighbours matter — useful once real labels exist; overkill for pure distillation. |

### The biggest lever: the training corpus

The current checkpoint saw 12 meshes (9 train / 3 val). Distillation
generalises when the corpus covers the anomaly *types* the features encode.
Priority additions:

1. **Every Shap-E output** you generate (`generated_meshes/`) — these carry
   the actual hallucination statistics the loop will face.
2. **Deliberately corrupted meshes** — take clean meshes and inject floaters,
   spikes, and stretched patches programmatically. This gives balanced
   coverage of each feature channel *and* is the stepping stone to real
   labels (you know exactly which vertices you corrupted — see §10).

---

## 8. When retraining is MANDATORY

The GNN's target is the heuristic critic's output, so **the target moves
whenever the heuristic moves.** Retrain whenever any of these change:

- `compute_vertex_features()` — any feature added, removed, or reformulated.
- `CriticConfig` weights (`w_degree`, `w_edge_len`, `w_curvature`,
  `w_component`) — the distillation target is the *blend*, not the features.
- `_SimpleGCN` architecture — old checkpoints don't fit the new shape (and
  `load_state_dict` may silently no-op instead of erroring; see §9).

A stale checkpoint doesn't crash — it just quietly scores against an old
definition of "anomalous". Treat `gnn_critic.pt` + `gnn_critic_report.json`
as a pair: a checkpoint without a matching fresh report is unverified.

---

## 9. Known pitfalls (each one has actually happened)

1. **Silent checkpoint no-op.** `_SimpleGCN.load_state_dict()` only loads if
   the dict has a `"conv1"` key; anything else (e.g. the old flat-format
   `gnn_critic.pt` that was committed for months) is ignored and the model
   keeps **random weights** with no error. If GNN results look like noise,
   check the checkpoint format first, then the report.
2. **Silent fallback to the heuristic.** `build_critic()` catches *all*
   exceptions from `GnnCritic` construction and returns `HeuristicCritic`.
   If torch-geometric is missing or the checkpoint path is wrong, your
   "GNN run" is actually a heuristic run. Verify which critic you got when
   comparing conditions (e.g. temporarily log `type(critic).__name__`).
3. **Wrong interpreter.** Use `.\.venv\Scripts\python.exe` from the repo
   root, never bare `python`. A system-Python run once silently broke the
   CLIP/SDS stack; the same failure mode applies here (torch-geometric lives
   only in the project venv).
4. **Existing checkpoint ≠ valid checkpoint.** Always read
   `gnn_critic_report.json` (§6) before trusting `gnn_critic.pt`.
5. **Guard re-check before deployment.** Any critic change shifts *where*
   the refinement loop moves vertices. Before flipping the live server's
   default critic to GNN, re-run the geometry-preservation guard check (the
   "never destroy > 12 % surface area / > 15 % growth" invariant) so a
   sharper critic can't push the optimizer into destructive moves.
6. **Don't validate on vertices of training meshes.** The per-mesh split in
   gnn_train.py exists for a reason; if you rewrite the training loop, keep
   it.

---

## 10. Deployment — using the trained critic in the pipeline

```python
from critic import build_critic, CriticConfig

critic = build_critic(CriticConfig(use_gnn=True, gnn_checkpoint="gnn_critic.pt"))
scores = critic.score(mesh)   # (V,) in [0,1]
```

Entry points already wired for it:

| Entry point | Flags |
|---|---|
| Single-pass pipeline ([src/agd_pipeline.py](../../src/agd_pipeline.py)) | `--use-gnn --gnn-checkpoint gnn_critic.pt` |
| Refinement loop CLI ([src/refinement/cli.py](../../src/refinement/cli.py)) | `--use-gnn --gnn-checkpoint gnn_critic.pt` |
| Ablation ([src/ablation.py](../../src/ablation.py)) | `--gnn-checkpoint gnn_critic.pt` (enables the `gnn_6v` condition) |

Downstream, nothing else changes: grounding (`build_region_weights`) takes
the top-scoring fraction, expands by rings, and fuses with view-detector
bias exactly as with the heuristic critic — the GNN only changes *which*
vertices carry weight.

### Acceptance checklist before making GNN the default

- [ ] Fresh `gnn_critic_report.json`: val MAE ≤ 0.03, r > 0.85 on anomalous val meshes.
- [ ] Ablation `gnn_6v` vs. `heuristic_6v`: Chamfer distance / SSIM equal or better on a held-out mesh.
- [ ] Geometry-preservation guard never triggers more often than with the heuristic critic on the test set.
- [ ] Visual check of one score heat-map: blobs/spikes light up as regions, not speckle.

---

## 11. Upgrade roadmap (beyond distillation)

In order of value-for-effort:

1. **Synthetic ground truth → real supervision.** Corrupt clean meshes
   programmatically (inject floaters, spikes, stretched patches) and label
   the corrupted vertices 1, the rest 0. Train against *that* instead of the
   heuristic score. The GNN then stops being capped by the heuristic's
   quality and can genuinely surpass it — right now, by construction, the
   heuristic is its ceiling.
2. **Multi-view-aware target.** Blend the fused per-view detector severity
   (projected to vertices by `project_view_scores_to_vertices`) into the
   training target so the critic internalises photometric evidence, not only
   intrinsic geometry.
3. **Critic-gradient distillation.** Once trusted, the GNN critic is
   differentiable end-to-end — its gradient w.r.t. vertex positions can serve
   as a refinement *direction* (a term in Stage 5's energy), not just a
   *mask* for Stage 4. This is the "critic-gradient path" from the
   [Critic & Distillation flow doc](Critic_Distillation_Flow.md) §5.B.1.
4. **Richer operators** (GAT/SAGE, 3-hop) — only after 1–2 provide a target
   worth the capacity; for pure distillation, `_SimpleGCN` already achieves
   r ≈ 0.94 and more capacity mostly buys overfit.

---

## 12. TL;DR runbook

```powershell
# 1. (After any critic/feature change) retrain:
.\.venv\Scripts\python.exe src\gnn_train.py --input-dir 3d_samples generated_meshes --epochs 300

# 2. Validate: open gnn_critic_report.json — val MAE ≤ 0.03, r > 0.85 on anomalous meshes
#    (ignore low r on smooth meshes like bunny/horse — judge those by MAE).

# 3. A/B in the real loop:
.\.venv\Scripts\python.exe src\ablation.py --input-dir 3d_samples --meshes Mr_Bean.obj --gnn-checkpoint gnn_critic.pt

# 4. Deploy: pass --use-gnn --gnn-checkpoint gnn_critic.pt to the pipeline / loop CLI.
#    Re-check the geometry-preservation guard before changing any default.
```
