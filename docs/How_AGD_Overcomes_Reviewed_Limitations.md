# How AGD Overcomes the Limitations Identified in Section 2.7

**Purpose.** Section 2.7 identified four convergent limitations in the reviewed literature. This document states, for each one, (a) *why* the limitation exists — formally, not rhetorically, (b) *what mechanism* in AGD removes it, (c) the *equations* that mechanism implements, and (d) *measured evidence* from this project's own runs.

Section 5 states honestly what is **not** overcome. A limitation section that claims four-for-four with no residue is not credible; the boundaries are drawn there.

**Notation.** A mesh is `M = (V, F)` with vertex matrix `V ∈ ℝ^{n×3}` and face set `F` of triangles storing vertex *indices*. `E` is the set of unique edges induced by `F`. `A(M)` denotes surface area, `C(M)` connected components, `g(M)` genus, `χ(M)` Euler characteristic. `ℛ(M, π)` is the render of `M` from camera `π`.

**Companion document.** Metric definitions (components, genus, watertightness, Chamfer) are in [Topological_and_Surface_Metrics_Explained.md](Topological_and_Surface_Metrics_Explained.md). This document assumes them.

---

## 1. Limitation 1 — Geometry Blindness of the Optimization Objective

> *"SDS and its variants define loss entirely in 2D pixel space, so no term penalizes topological invalidity."*

### 1.1 Why the limitation exists — stated formally

Score Distillation Sampling optimizes parameters `θ` of a 3D representation through a differentiable renderer `ℛ`:

$$ \nabla_\theta \mathcal{L}_{\mathrm{SDS}} = \mathbb{E}_{t,\epsilon}\!\left[\, w(t)\,\bigl(\hat{\epsilon}_\phi(z_t; y, t) - \epsilon\bigr)\, \frac{\partial z}{\partial \mathcal{I}} \frac{\partial \mathcal{I}}{\partial \theta} \right], \qquad \mathcal{I} = \mathcal{R}(M_\theta, \pi) $$

Every term is defined on the **rendered image** `𝓘`. The diffusion prior `ε̂_φ` is a density over pixel space. There is no factor anywhere in this expression that reads `C(M)`, `g(M)`, or `χ(M)`.

This is not merely an omission that a better prior could fix. The deeper problem is that the *optimizer itself* cannot act on topology, which the following makes precise.

### 1.2 Proposition (Topological Invariance of Vertex Displacement)

> **Proposition 1.** Let `M = (V, F)` and let `M' = (V', F)` be obtained by any update to vertex positions that leaves the face set `F` unchanged. Then
> $$ \chi(M') = \chi(M), \qquad g(M') = g(M), \qquad C(M') = C(M), \qquad \mathrm{watertight}(M') = \mathrm{watertight}(M). $$

**Proof.** Each invariant is a function of `F` alone.

1. `E` is derived from `F` by taking the three index-pairs of every triangle and deduplicating. `F` unchanged ⟹ `E` unchanged ⟹ `n_v, n_e, n_f` unchanged ⟹ `χ = n_v − n_e + n_f` unchanged, and `g = (2 − χ)/2` with it.
2. The adjacency graph `G = (V, E)` has the same arc set, so its partition into equivalence classes under reachability is identical ⟹ `C` unchanged.
3. The incidence count `deg_F(e) = |{f ∈ F : e ⊂ f}|` is computed from `F` only ⟹ the predicate `∀e: deg_F(e) = 2` is unchanged. ∎

> **Corollary 1.1.** Topological defects — spurious handles, floating components, non-watertight shells — lie **outside the reachable set** of any purely gradient-based optimizer over vertex positions, including SDS, CLIP guidance, and Laplacian smoothing. No learning rate, no schedule, and no number of iterations changes this.

This corollary is the theoretical justification for AGD's architecture. It converts "SDS does not fix topology" from an empirical complaint into a statement that *cannot* be false.

### 1.3 AGD's response — a two-channel correction operator

AGD splits correction into two channels, because Proposition 1 says one channel is provably insufficient:

| Channel | Acts on | Can change topology? | Mechanism |
|---|---|---|---|
| **Topological** | `F` (discrete) | **Yes** | floater removal, hole filling, volumetric re-extraction |
| **Geometric** | `V` (continuous) | No (Prop. 1) | weighted anchored-Laplacian / CLIP / SDS steps |

The topological channel does not perform gradient descent. Volumetric re-extraction rebuilds the mesh from an occupancy field:

$$ \Omega = \mathrm{voxelize}(M, p), \quad p = \frac{\max(\mathrm{extent}(M))}{r} $$
$$ \Omega_{\text{closed}} = \bigl(\Omega \oplus B_\rho\bigr) \ominus B_\rho, \qquad \Omega_{\text{solid}} = \neg\,\mathrm{FloodFill}_{\text{exterior}}\bigl(\neg\,\Omega_{\text{closed}}\bigr) $$
$$ M' = \mathrm{MarchingCubes}\bigl(G_\sigma * \mathbb{1}_{\Omega_{\text{solid}}},\; \text{level}=0.5\bigr) $$

where `⊕`/`⊖` are morphological dilation/erosion by a ball of radius `ρ`, and `G_σ` is a Gaussian. Because marching cubes emits a closed iso-surface by construction, `M'` is watertight with `C = 1` **regardless of the input topology** — the defect is fixed by construction, not by descent.

### 1.4 The explicit geometric objective

Where SDS scores a render, AGD's discriminator scores the **mesh**:

$$ S(M) = 0.20\,\pi_{\text{comp}} + 0.30\,\pi_{\text{genus}} + 0.15\,\pi_{\text{var}} + 0.10\,\pi_{\text{fiedler}} + 0.10\,\pi_{\text{cot}} + 0.15\,\pi_{\text{qual}} $$

with the topological penalties normalised against ideal-object thresholds `τ_C = 1`, `τ_g = 0`:

$$ \pi_{\text{comp}} = \min\!\left(1, \frac{C(M) - \tau_C}{5}\right), \qquad \pi_{\text{genus}} = \min\!\left(1, \frac{|g(M)| - \tau_g}{10}\right) $$

and the spectral terms derived from the graph Laplacian `L = D − A`:

$$ \pi_{\text{var}} = \min\!\left(1, \frac{\mathrm{Var}(\lambda(L))}{\tau_{\text{var}}}\right), \qquad \pi_{\text{fiedler}} = \min\!\left(1, \max\!\left(0, \frac{\tau_\lambda - \lambda_2(L)}{\tau_\lambda}\right)\right) $$

`λ₂` is the Fiedler value (algebraic connectivity); a near-zero `λ₂` signals a mesh on the verge of disconnection even when `C = 1`. The variance is obtained without eigendecomposition via traces:

$$ \mathrm{Var}(\lambda) = \frac{\mathrm{tr}(L^2)}{n} - \left(\frac{\mathrm{tr}(L)}{n}\right)^{\!2} $$

which is `O(n_e)` rather than `O(n³)` — the reason the score can be polled every iteration.

**Contrast in one line:** `L_SDS` is a functional of `ℛ(M, π)`; `S` is a functional of `M`. The former is geometry-blind by construction; the latter cannot be.

### 1.5 Worked example — the corrupted sofa

`sofa/sofa_0681`, corrupted then repaired ([gt_recovery.csv](reports/eval/gt_recovery.csv)):

| Stage | `C` | `g` | watertight | `χ` |
|---|---|---|---|---|
| corrupted | 8 | 8699.0 | False | −17396 |
| surface repair only | 2 | 110.5 | False | −219 |
| **volumetric re-extraction** | **1** | **0.0** | **True** | **2** |

Surface repair — which moves and deletes but cannot rebuild — reduces the defect by 98.7% and still cannot reach `g = 0` or watertightness. Only the channel that rewrites `F` reaches `χ = 2`. This is Corollary 1.1 observed in data.

### 1.6 Aggregate evidence (N = 23 meshes)

From [gt_recovery_summary.txt](reports/eval/gt_recovery_summary.txt):

| metric | corrupted | repair(surface) | repair(voxel) |
|---|---|---|---|
| Chamfer ↓ | 0.0401 | 0.0308 | **0.0242** |
| HD95 ↓ | 0.0867 | 0.0675 | **0.0305** |
| Normal consistency ↑ | 0.7864 | 0.8261 | **0.8971** |
| Angular error (deg) ↓ | 21.62 | 18.28 | **12.88** |
| components ↓ | 8.00 | 2.00 | **1.22** |
| \|genus\| ↓ | 6209.02 | 276.04 | **24.17** |
| watertight ↑ | 0.00 | 0.00 | **0.78** |

Wilcoxon signed-rank, voxel repair vs. corrupted, on Chamfer-to-ground-truth: **median Δ = +39.2%, W = 0.0, p < 0.0001, rank-biserial effect size = +1.00**. The effect size of 1.00 means the repair improved Chamfer on *every one* of the 23 meshes — a perfect ordering, not an average trend.

---

## 2. Limitation 2 — Absence of Vertex-Level Correction Signals

> *"No prior method produces a spatially precise per-vertex correction gradient derived from 3D geometric analysis."*

### 2.1 Why the limitation exists

An image-space loss produces one scalar per render. Backpropagating it through the rasterizer distributes gradient to all visible vertices *in proportion to their effect on the image*, not in proportion to how defective they are. A hallucinated spike and the clean panel beside it receive gradient of comparable magnitude if they occupy comparable pixel area. The signal has no notion of *"this vertex is wrong."*

### 2.2 AGD's response — a per-vertex anomaly field

The critic computes a feature vector `x_i ∈ ℝ⁴` for every vertex, each component measuring a distinct, geometrically-motivated defect signature:

**(1) Degree anomaly** — irregular connectivity, `d_i = deg(v_i)`:
$$ x_i^{(1)} = \frac{d_i - \mu_d}{\sigma_d} $$

**(2) Edge-length anomaly** — stretched or collapsed neighbourhoods, `ℓ̄_i` = mean incident edge length:
$$ x_i^{(2)} = \frac{\bar{\ell}_i - \mu_\ell}{\sigma_\ell} $$

**(3) Curvature anomaly** — spikes, creases, self-intersecting sheets. With `n_i` the vertex normal and `n̄_i` the normalized mean of its neighbours' normals:
$$ x_i^{(3)} = \mathrm{clip}\bigl(1 - \langle n_i,\, \bar{n}_i \rangle,\; 0,\; 1\bigr) $$

**(4) Floater score** — membership of a small disconnected component:
$$ x_i^{(4)} = \mathrm{clip}\!\left(1 - \frac{|\mathcal{C}(v_i)|}{\max_j |\mathcal{C}_j|},\; 0,\; 1\right) $$

The heuristic critic blends them with weights `w = (0.15, 0.15, 0.35, 0.35)`:

$$ s_i = \mathrm{clip}\!\left(\frac{\mathbf{w}^\top \mathbf{x}_i}{\sum_k w_k},\; 0,\; 1\right) \;\in [0,1] $$

Curvature and floater carry 70% of the weight jointly, because they are the two features that localise *hallucination* specifically rather than mere tessellation irregularity.

### 2.3 The learned critic — distillation into a GNN

A fixed linear blend cannot express "a high-curvature vertex is only anomalous if its *neighbours* are also anomalous." A two-layer graph convolutional network is trained to regress `s_i` while propagating information across the mesh graph:

$$ H^{(1)} = \mathrm{ReLU}\bigl(\hat{A}\,X\,W^{(0)}\bigr), \qquad \hat{s} = \sigma\bigl(\hat{A}\,H^{(1)}\,W^{(1)}\bigr) $$

with the symmetrically-normalised adjacency (standard GCN propagation):

$$ \hat{A} = \tilde{D}^{-1/2}(A + I)\,\tilde{D}^{-1/2}, \qquad \tilde{D}_{ii} = \sum_j (A + I)_{ij} $$

trained under mean-squared error against the heuristic teacher:

$$ \mathcal{L}_{\text{critic}} = \frac{1}{n}\sum_{i=1}^{n}\bigl(\hat{s}_i - s_i\bigr)^2 $$

**Measured** ([gnn_critic_report.json](../gnn_critic_report.json)): 300 training meshes, 100 validation meshes, 60 epochs. Best validation **MSE = 0.0040**; per-mesh Pearson correlation **mean r = 0.845, median r = 0.908**. Two message-passing rounds give each vertex a 2-hop receptive field, so the learned score is contextual where the heuristic is pointwise.

### 2.4 From scores to a spatially targeted update

Scores become per-vertex correction weights. Let `k = ⌈τ_top · n⌉` and `θ_k` the `k`-th largest score; the mask `𝕄 = {i : s_i ≥ θ_k}` is dilated by `h` graph hops:

$$ w_i = \begin{cases} w_{\min} + \tilde{s}_i\,(w_{\max} - w_{\min}) & i \in \mathcal{M}^{(h)} \\[2pt] w_{\min} & \text{otherwise} \end{cases}, \qquad \tilde{s}_i = \frac{s_i - \min_j s_j}{\max_j s_j - \min_j s_j} $$

The optimizer step is then **modulated per vertex**:

$$ \boxed{\; v_i \;\leftarrow\; v_i \;-\; \eta_t \Bigl[\, \lambda_{\text{geo}}\,(\mathbf{L}v)_i \;+\; \lambda_{\text{dist}}\,\bigl(v_i - v_i^{\text{anchor}}\bigr) \Bigr]\, w_i \;} $$

Two terms with opposite jobs: `L v` is the Laplacian (denoising, removes hallucinated high-frequency structure), and `(v − v_anchor)` is a **fidelity spring** to the input, preventing drift. The schedule ramps them across outer iterations,

$$ \lambda(t) = (1 - \tfrac{t}{T-1})\,\lambda_{\text{start}} + \tfrac{t}{T-1}\,\lambda_{\text{end}} $$

starting denoise-heavy (`λ_geo = 0.5`) and ending fidelity-heavy (`λ_dist = 0.7`), so early rounds correct aggressively and late rounds lock in the recovered shape. Each step is clamped to a fraction of the bounding-box diagonal:

$$ \lVert \Delta v_i \rVert \le c \cdot \mathrm{diag}(M), \qquad c = 0.006 $$

**This is the precise sense in which Limitation 2 is removed:** `w_i` is indexed by vertex. A clean panel with `s_i ≈ 0` receives `w_i = w_min = 0.1` and is essentially frozen; a hallucinated spike with `s_i ≈ 1` receives `w_i = 1.0` and is corrected at full strength. An image-space loss has no such index.

### 2.5 Worked example

Take a mesh where vertex 4001 sits on a 20-vertex floating fragment beside a 50,000-vertex body, and vertex 12 sits on a clean flat panel.

| | `x^{(1)}` deg | `x^{(2)}` len | `x^{(3)}` curv | `x^{(4)}` float | `s_i` | `w_i` |
|---|---|---|---|---|---|---|
| v₁₂ (clean panel) | 0.02 | 0.05 | 0.01 | 0.000 | **0.014** | **0.10** |
| v₄₀₀₁ (floater) | 0.85 | 0.48 | 0.75 | 0.9996 | **0.812** | **0.93** |

$$ s_{4001} = \frac{0.15(0.85) + 0.15(0.48) + 0.35(0.75) + 0.35(0.9996)}{1.00} = 0.812 $$

(The weights sum to 1, so `s` is a convex combination whenever the features lie in `[0,1]`; the z-scored features 1–2 can exceed 1, in which case `s` saturates at the clip.)

The floater is corrected **9.3× harder** than the clean panel, from a signal derived entirely from 3D geometry — no render involved.

---

## 3. Limitation 3 — The Semantic Bottleneck Between Detection and Correction

> *"Language-mediated feedback discards the spatial precision required for targeted geometric correction, and the correction channel that remains, an image-space loss, is incapable of altering topology."*

### 3.1 Why the limitation exists — a capacity argument

Consider a loop that detects defects with a vision–language model and feeds the result back as text. The detector emits a description `D` — a sentence such as *"the chair has a spurious hole in the seat."* The correction requires a field over vertices, `s ∈ [0,1]^n`.

$$ \underbrace{|D|}_{O(1)\ \text{in } n} \;\ll\; \underbrace{H(\mathbf{s})}_{O(n)} $$

A natural-language description has length independent of mesh resolution. The required correction signal grows linearly with it. **For sufficiently large `n` the language channel cannot carry the spatial information, regardless of how good the language model is.** This is a channel-capacity limit, not a model-quality limit — and it explains why scaling the VLM does not dissolve the bottleneck.

Compounding it, Corollary 1.1 already established that the surviving correction channel (an image-space loss over vertex positions) cannot alter topology. So the language-mediated architecture is squeezed from both sides: the channel that knows *what* is wrong cannot say *where*, and the channel that can act cannot change *what kind* of thing is wrong.

### 3.2 AGD's response — refuse to route spatial information through language

AGD does not attempt to widen the language channel. It assigns each channel only the role its capacity supports:

| Channel | Carrier | Cardinality | Answers | Implementation |
|---|---|---|---|---|
| **Semantic** | `b_global ∈ [0,1]` | 1 scalar | *"is something wrong at all?"* | VLM / LMM detector, CLIP-vs-photo |
| **Geometric** | `s ∈ [0,1]^n` | `n` scalars | *"**where** is it wrong?"* | critic + projection grounding |
| **Topological** | discrete edits to `F` | changes `F` | *"**what kind** of wrong?"* | repair stage |

The VLM is asked for a holistic judgement — exactly the `O(1)` quantity it can reliably provide — and never asked to localise. Localisation comes from geometry.

### 3.3 Projection grounding — recovering spatial precision from per-view scores

Per-view severities `σ_k` are converted into a per-vertex field by rendering-consistent projection with an explicit visibility test. For view `k` with rotation `R_k`, camera direction `d_k`, focal length `f = (G/2)/\tan(\text{fov}/2)`:

$$ \mathbf{p}_i^{(k)} = R_k\,\frac{v_i - \bar{v}}{\max_j \lVert v_j - \bar{v}\rVert}, \qquad (u_i, w_i) = \left( f\frac{p_{i,x}}{z_i} + \tfrac{G}{2},\;\; f\frac{p_{i,y}}{z_i} + \tfrac{G}{2} \right) $$

A vertex receives view `k`'s severity only if it both faces the camera and survives a `G×G` z-buffer occlusion test:

$$ \mathrm{vis}_k(i) = \bigl[\langle n_i, d_k\rangle < 0\bigr] \;\wedge\; \bigl[\, z_i \le Z_k(u_i, w_i) + \varepsilon \,\bigr] $$

$$ \boxed{\; b_i = \max_k \bigl\{\, \sigma_k \cdot \mathrm{vis}_k(i) \,\bigr\} \;} $$

Max-accumulation (not summation) is deliberate: a defect visible from one angle should not be diluted by the many views from which it is hidden.

### 3.4 Fusion — combining the channels without letting the scalar dominate

Detector outputs are fused by max, weighted per detector:

$$ \sigma_k^{\text{fused}} = \max_{d \in \mathcal{D}} \bigl( \omega_d \cdot \sigma_k^{(d)} \bigr), \qquad b_{\text{global}} = \max_{d \in \mathcal{D}} \bigl( \mathrm{clip}(\omega_d \cdot b^{(d)}_{\text{global}},\, 0,\, 1) \bigr) $$

and the semantic scalar enters only as an additive floor on the geometric field:

$$ w_i \leftarrow \mathrm{clip}\Bigl( w_i + b_{\text{global}}\,(w_{\max} - w_{\min}),\;\; w_{\min},\; w_{\max} \Bigr) $$

The semantic channel can raise the *overall* correction pressure; it can never overwrite *where* correction is applied. Spatial precision is structurally protected from the low-capacity channel.

### 3.5 Worked example

A VLM reports *"the object appears to have an unnatural protrusion"* → `b_global = 0.6`. Alone, this is one scalar for a 60,000-vertex mesh: it cannot locate anything. In AGD:

1. Geometric critic gives `s`, peaking at `s ≈ 0.9` on the 340 vertices of the protrusion.
2. Projection grounding confirms the views that see it carry severity `σ = 0.7`, splatted onto those same vertices.
3. `b_global = 0.6` lifts the floor everywhere: `w_min` effectively rises from 0.1 to `0.1 + 0.6(0.9) = 0.64`.
4. Protrusion vertices reach `w ≈ 1.0`; the rest sit at `≈ 0.64`.

The language channel supplied **urgency**; the geometric channel supplied **address**. Neither is asked to do the other's job.

---

## 4. Limitation 4 — The Architectural Access Requirement

> *"Every mitigation method reviewed requires access to the generation process, and therefore cannot be applied to the growing volume of assets produced by closed commercial services."*

### 4.1 Why the limitation exists

Every reviewed mitigation modifies the *optimization* that produces the asset — an extra loss term, a modified guidance schedule, an auxiliary supervision signal. Formally, each is a map on generator parameters:

$$ \mathcal{G}_{\text{prior}} : \Theta \to \Theta, \qquad \theta \mapsto \theta - \eta\,\nabla_\theta\bigl(\mathcal{L}_{\text{SDS}} + \mathcal{L}_{\text{aux}}\bigr) $$

This requires `∇_θ` — differentiability through the generator, and therefore access to its weights and its sampling loop. A closed commercial service exposes neither. The method is inapplicable *in principle*, not merely inconvenient.

### 4.2 AGD's response — a post-hoc operator on mesh space

AGD is a map on the space of meshes `𝕄`, not on parameter space:

$$ \boxed{\; \mathcal{A} : \mathbb{M} \to \mathbb{M}, \qquad \mathcal{A}(M_0) = M_{t^\*} \;} $$

defined by the iterate sequence

$$ M_{t+1} = \Phi(M_t) = \bigl(\mathcal{O}_{\text{geo}} \circ \mathcal{T}_{\text{topo}}\bigr)(M_t) $$

with the best admissible iterate selected under the geometry-preservation guard:

$$ t^\* = \arg\min_{t \in \mathcal{F}} J(M_t), \qquad \mathcal{F} = \Bigl\{\, t \;:\; 1 - \tfrac{A(M_t)}{A_{\text{ref}}} \le 0.12 \;\;\wedge\;\; \tfrac{A(M_t)}{A_{\text{ref}}} - 1 \le 0.15 \,\Bigr\} $$

$$ J(M_t) = S_{\text{loop}}(M_t) + \gamma \cdot \max\!\left(0,\; \left|1 - \tfrac{A(M_t)}{A_{\text{ref}}}\right| - \delta \right), \qquad \gamma = 2.0,\; \delta = 0.02 $$

The signature is the argument. `𝒜` consumes a mesh and returns a mesh. It never references `θ`, never differentiates through the generator, and never inspects how `M₀` was produced.

> **Proposition 2.** `𝒜` is generator-agnostic: for any two generators `G₁, G₂` producing the same mesh `M₀`, `𝒜(M₀)` is identical.
>
> **Proof.** `Φ` is a function of `M_t` alone; `J` and `ℱ` depend only on `A(·)` and `S_loop(·)`, both functionals of the mesh. No term in the recursion reads generator state. ∎

Because the candidate set `ℱ` is seeded with the unedited input, `𝒜` also satisfies a **non-regression property on the refinement stage**: if no admissible edit improves `J`, then `t* = 0` and `𝒜(M₀) = M₀`. The loop cannot return a refinement worse than its input. (This holds for refinement only — see §5.2.)

### 4.3 Evidence

The generator survey exercises the same operator across three generators of different classes — Shap-E (open weights, local), TripoSR (open weights, local), and **Tripo3D (closed commercial API)**. Only the mesh crosses the boundary. Tripo3D exposes no gradients, no weights, and no optimization loop, and is therefore unreachable by every method in the review; it is nonetheless a valid input to `𝒜`.

This is the reason the contribution is positioned as a **correction layer** rather than a generation improvement.

---

## 5. What Is *Not* Overcome — Stated Boundaries

Claiming four-for-four with no residue would be an overclaim. Three boundaries are load-bearing for how the contribution should be assessed.

### 5.1 Semantic mismatch is out of scope

Generated-mesh failures separate into three classes:

| Class | Example | `C` / `g` / watertight | AGD |
|---|---|---|---|
| **A — Structural** | floaters, tunnels, cracks, non-manifold edges | detects | **corrects** |
| **B — Surface noise** | crumpling, spikes, roughness | partially | **partially corrects** |
| **C — Semantic / proportional** | wrong object, three legs instead of four | `C=1, g=0, watertight` — **all pass** | **cannot correct** |

A three-legged chair scores perfectly on every topological metric. Class C is invisible to the objective *and* unreachable by the operator: the anchor term `λ_dist(v − v_anchor)` is a spring to the input, so if the input is the wrong object, the anchor holds it there. Correcting Class C requires **re-generation**, not repair.

This is consistent with the stated objectives, which are scoped to *geometric* anomalies and manifold quality — not to semantic fidelity. Class C is out of scope by definition, and should be named as such rather than left implicit.

### 5.2 The guard does not cover the repair stage — and a measured regression

The non-regression property of §4.2 applies to **refinement**. The repair stage is deliberately exempt: the guard's area reference is re-baselined to the *post-repair* mesh, because a legitimate repair (deleting floaters, discarding interior shells) can easily exceed the 12% loss cap before refinement takes a single step.

The cost of that exemption is measurable. On a clean generated desk (job `dcf354a45011`), volumetric re-extraction at `r = 160, σ = 0.8`:

| | dihedral mean | faces bent > 5° | genus | watertight |
|---|---|---|---|---|
| input | 2.82° | 10.2% | 3.0 | True |
| after repair | **10.08°** | **53.2%** | **0.0** | True |

Topology improved exactly as designed (`g: 3 → 0`). Surface flatness degraded **3.6×**. Chamfer moved only 1.59% of the bounding-box diagonal, so positions are nearly unchanged — the damage is entirely in the **normals**.

The reason nothing caught it: the repair acceptance test is area-only,

$$ \text{accept} \iff 0.4 \le \frac{A(M')}{A(M)} \le 2.5, $$

and it measured **0.98**. Shallow corrugation barely changes surface area, so an area-based test is structurally blind to it.

**The general statement — and this is a finding, not merely a defect:**

> Volumetric re-extraction trades surface fidelity for topological correctness, and the trade is **invisible to area- and Chamfer-based acceptance tests**. Only a normal- or dihedral-based criterion detects it.

The direction of the trade depends on input quality, which is why it was not caught earlier: on the *corrupted* sofa benchmark, voxel repair **improved** normal consistency (0.786 → 0.897, §1.6); on a *clean* desk it degrades it. Nothing in the pipeline currently decides which regime the input is in.

**Proposed remedy** — extend the acceptance test with a normal-fidelity term:

$$ \text{accept} \iff \underbrace{0.4 \le \tfrac{A(M')}{A(M)} \le 2.5}_{\text{existing}} \;\wedge\; \underbrace{\mathrm{NCS}(M, M') \ge \tau_n}_{\text{new}} \;\wedge\; \underbrace{\tfrac{\overline{\vartheta}(M')}{\overline{\vartheta}(M)} \le \kappa}_{\text{new}} $$

where `NCS` is the normal-consistency score already implemented in [geometry_metrics.py](../src/geometry_metrics.py), `ϑ̄` is the mean dihedral angle across adjacent faces,

$$ \overline{\vartheta}(M) = \frac{1}{|\mathcal{A}_F|}\sum_{(f_1,f_2) \in \mathcal{A}_F} \arccos\bigl\langle n_{f_1},\, n_{f_2} \bigr\rangle, $$

with suggested `τ_n ≈ 0.85`, `κ ≈ 2.0`. On the desk case this yields `ϑ̄' / ϑ̄ = 3.57 > κ` ⟹ **rejected**, and the clean input is retained. Falling back to surface-only repair on rejection preserves flatness while still removing floaters.

### 5.3 Genus is a defect index, not a certified invariant

The implementation computes `g = (2 − χ)/2`, which is exact only for a closed, orientable, connected surface. With `b` boundary loops and `C` components the true relation is `χ = 2C − 2g − b`, so the reported value is inflated by `b/2` and shifted by `C − 1`. A reading of 8699 is not 8699 handles; it is thousands of open boundary loops counted through the closed-surface formula.

This does not invalidate its use. The quantity is monotone in defect severity and collapses to exactly `0.0` when — and only when — the surface becomes a clean closed shell, which is precisely the property an optimisation target needs. It should be reported as a **topological defect index**, with the closed-surface caveat stated.

---

## 6. Summary — Limitation to Mechanism to Evidence

| § 2.7 Limitation | Root cause (formal) | AGD mechanism | Key equation | Measured evidence |
|---|---|---|---|---|
| **1. Geometry blindness** | `L_SDS` is a functional of `ℛ(M,π)`; and by **Prop. 1** vertex displacement cannot change `χ, g, C` | Mesh-space objective `S(M)` + a discrete topological channel that rewrites `F` | `S = 0.20π_c + 0.30π_g + 0.15π_v + 0.10π_f + 0.10π_ct + 0.15π_q` | genus 8699 → 0; N=23: `\|g\|` 6209 → 24, watertight 0 → 0.78, Wilcoxon p < 0.0001, effect 1.00 |
| **2. No per-vertex signal** | Image-space gradient is proportional to pixel influence, not to defect | 4-feature critic + GNN distillation + per-vertex weight modulation | `v_i ← v_i − η[λ_geo(Lv)_i + λ_d(v_i − v_i^a)]·w_i` | GNN val MSE 0.0040, mean Pearson r = 0.845 (100 meshes) |
| **3. Semantic bottleneck** | `\|D\| = O(1)` but `H(s) = O(n)` — a channel-capacity limit | Three separated channels; language carries only `b_global ∈ [0,1]`; z-buffer projection supplies locality | `b_i = max_k{σ_k · vis_k(i)}` | Spatial precision retained at 60k vertices from a 1-scalar semantic input |
| **4. Architectural access** | Prior methods are maps `Θ → Θ`, needing `∇_θ` | Post-hoc operator `𝒜 : 𝕄 → 𝕄` (**Prop. 2**) | `M_{t+1} = (O_geo ∘ T_topo)(M_t)` | Runs on Tripo3D, a closed commercial API with no exposed gradients |

**Residual boundaries (§5):** Class-C semantic mismatch is out of scope by construction; the repair stage is outside the non-regression guard and can degrade surface normals (measured 3.6× on a clean desk), for which a normal-fidelity acceptance criterion is proposed; and genus is a defect index rather than a certified invariant.

---

### Cross-references

- Metric definitions and worked examples — [Topological_and_Surface_Metrics_Explained.md](Topological_and_Surface_Metrics_Explained.md)
- Discriminator / hallucination score — [src/discriminator.py](../src/discriminator.py)
- Per-vertex critic and GNN — [src/critic.py](../src/critic.py), [src/gnn_train.py](../src/gnn_train.py)
- Projection grounding — [src/grounding.py](../src/grounding.py)
- Topological repair channel — [src/refinement/repair.py](../src/refinement/repair.py)
- Loop, guard, best-iterate selection — [src/refinement/loop.py](../src/refinement/loop.py)
- Benchmark — [scripts/gt_recovery_benchmark.py](../scripts/gt_recovery_benchmark.py), [docs/reports/eval/](reports/eval/)
