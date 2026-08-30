# CHAPTER 1

# INTRODUCTION

## 1.1 Introduction

Generative artificial intelligence has made the automatic creation of
three-dimensional (3D) content practical, with applications across virtual and
augmented reality, gaming, architectural visualisation, e-commerce and digital
media. The foundation of this progress was Neural Radiance Fields [1], which
demonstrated that complex 3D scenes could be represented as continuous volumetric
functions learned entirely from two-dimensional observations. DreamFusion [2]
extended that idea into generative territory through Score Distillation Sampling
(SDS), using a pre-trained 2D diffusion model as the supervisory signal for
optimising a 3D representation, and thereby enabling zero-shot generation without
any 3D training data. Subsequent systems improved resolution, speed and
appearance quality [3], [4], [5], and a parallel family of feed-forward models
learned to emit 3D structure directly from a single image or prompt in seconds
rather than hours [6], [7].

A limitation persists across both families. The supervisory signal is defined in
2D pixel space, and a 2D prior has no explicit representation of 3D geometry or
topology. Consequently a generated object may be individually plausible in every
rendered view while being structurally incoherent as a solid. This failure mode
is termed a **geometric hallucination**: structure the generator invented rather
than inferred. Characteristic instances include the Janus artifact of duplicated
frontal features, floating disconnected fragments, spurious handles and tunnels
that pass through a surface which should be closed, and interior shells hidden
entirely within the visible surface.

Existing mitigation strategies fall into two groups, and both stop short of
correcting geometry. The first modifies the guidance signal upstream of the 3D
representation, reshaping the diffusion score so that the optimisation is less
likely to converge on an inconsistent solution [8], [9]. Because these methods
act before any explicit surface exists, they reduce the probability of a
hallucination without providing any mechanism to repair one that has already been
produced. The second group introduces multimodal supervision: Hallo3D [10]
inspects rendered views with a large multimodal model and feeds the result back
into generation as an enhanced negative prompt. This is the closest prior work to
the present research, and its limitation is architectural rather than incidental.
Routing a detection through natural language collapses a spatially localised
observation into a text string, discarding the coordinates of the defect, and the
correction that follows is applied as an image-space loss, which cannot alter the
component count or genus of a mesh.

This thesis proposes **Adversarial Geometric Distillation (AGD)**, a
post-generation correction layer that closes this gap by keeping the entire
detect-and-correct cycle inside the geometric domain. AGD analyses a finished
mesh using spectral graph theory and algebraic topology, localises anomalous
structure to individual vertices through a projection-based grounding mechanism
that bypasses the natural-language channel entirely, and applies a bounded,
guarded refinement that edits only the implicated regions. This chapter states
the objectives, defines the problem, establishes the motivation, outlines the
proposed approach, records the resources available, and describes how the
remainder of the thesis is organised.

## 1.2 Objectives

The research pursues four objectives.

1. **Conduct a critical review of the literature** on geometric hallucination in
   generative 3D models, tracing how the evolution from volumetric neural fields
   to score-distilled and feed-forward generation produced specific classes of
   topological and structural error, and establishing which classes remain
   unaddressed.

2. **Perform an in-depth study of the relevant technology and define the research
   gap**, covering spectral graph theory, algebraic topological invariants,
   graph neural networks and multimodal detection, in order to identify precisely
   which technological capability is missing rather than merely which results are
   imperfect.

3. **Design and develop an extension that bridges the research gap** — the AGD
   framework — integrating a per-vertex geometric critic with a guarded
   refinement loop so that hallucination detections are expressed as spatial
   quantities and consumed directly as spatial corrections.

4. **Evaluate the extension's contribution to the artificial-intelligence body of
   knowledge**, using ground-truth recovery experiments on controlled corruptions,
   component-wise ablation on real generator output, and comparison against
   reproduced baseline conditions, reporting topological and surface-accuracy
   metrics with appropriate statistical treatment.

## 1.3 Problem in Brief

Contemporary generative 3D systems produce assets that are visually convincing
yet geometrically unreliable, because the objectives that drive them are defined
in 2D pixel space and carry no explicit understanding of 3D structure or
topology. The resulting artefacts are not cosmetic: a mesh with spurious handles
cannot be cleanly simplified, a mesh with floating fragments cannot be used in a
physics simulation, and a non-watertight mesh cannot be manufactured.

Existing mitigation methods provide only partial solutions. Score-space
interventions [8], [9] act before a surface exists and therefore cannot repair a
generated mesh. Multimodal approaches such as Hallo3D [10] can perceive that a
rendering looks wrong, but express that perception as natural language and act on
it through an image-space loss, which is provably incapable of changing the
component count or genus of a mesh — vertex movement alone cannot alter
topological invariants.

The central problem this research addresses is therefore: **how can hallucination
detection be transformed into direct, spatially grounded geometric feedback that
supports precise and reliable correction of an already-generated 3D asset?**

## 1.4 Background and Motivation

Progress in generative 3D has been rapid. NeRF [1] established learned volumetric
representation; DreamFusion [2] made generation possible without 3D supervision;
Magic3D [3], Fantasia3D [4] and ProlificDreamer [5] improved resolution, material
disentanglement and sample diversity; 3D Gaussian Splatting [11] transformed
rendering speed; and feed-forward systems such as Point-E [6], Shap-E [7] and
Zero-1-to-3 [12] reduced generation time from hours to seconds. Commercial
services now deliver textured assets from a single photograph in under a minute.

The motivation for this research is an observation that survives all of that
progress. Improvements in *visual* quality do not entail improvements in
*geometric* correctness, and increasingly they conceal geometric error rather
than remove it. A measurement conducted as part of this work across 68 raw
generator outputs (Chapter 7) found that a commercial image-to-3D service
eliminated floating fragments almost entirely relative to an open local
generator, while showing no advantage on spurious handles — the defect class that
a textured render is least able to reveal. An asset can therefore be inspected
visually, judged acceptable, and still be topologically unusable.

This has two consequences that together define the opportunity. First, visual
inspection is not a sufficient quality criterion for generated 3D geometry, so an
automated geometric audit is required. Second, because the residual defects are
topological rather than appearance-based, the correction mechanism must be able
to change topology — which image-space losses cannot do. The gap is thus not
merely that existing methods correct imperfectly, but that the dominant
remaining defect class lies outside the reach of the mechanisms they employ.

## 1.5 Novel Approach to Mitigating Geometric Hallucinations in Generated 3D Assets

This research proposes Adversarial Geometric Distillation as a post-generation
correction layer that operates entirely within the geometric domain.

The central hypothesis is that **geometric hallucinations can be corrected more
effectively when detection and correction are both expressed as spatial
quantities on the mesh, rather than mediated through a semantic or image-space
channel.**

Three commitments distinguish the approach. Detection is **geometry-native**: a
critic scores every vertex from connectivity, edge-length, curvature and
component-membership statistics, without consulting any image. Grounding is
**projective rather than linguistic**: per-view evidence is mapped back onto the
vertices each view can actually see, through a visibility test, producing a
per-vertex weight map that preserves the location of the defect. Correction is
**structural before it is geometric**: because vertex movement provably cannot
change component count or genus, a topology repair stage precedes the smoothing
optimisation, and a geometry-preservation guard ensures that no iteration is
accepted unless it improves on doing nothing.

The term *adversarial* is used in this thesis in a specific and limited sense: a
critic scores the mesh, refinement responds, and the cycle repeats. It denotes
this critic-versus-refinement feedback structure, **not** GAN-style min-max
training against a generator. This distinction is stated here because it is
load-bearing for how the contribution should be assessed.

AGD is evaluated on image-to-3D generators, in which a single photograph
conditions the output. The hallucination mechanism it targets — geometry driven
by 2D priors without explicit 3D supervision — is shared with text-to-3D SDS
pipelines, and the correction layer makes no assumption about how its input mesh
was produced. Because it acts after generation, it is additionally applicable to
closed commercial services whose optimisation loop is inaccessible, a class of
generator that upstream methods such as Hallo3D structurally cannot reach.

## 1.6 Resource Requirements

### 1.6.1 Hardware Requirements

The project proposal specified a workstation-class accelerator of the RTX
3090/4090 or A100 family with at least 24 GB of video memory. That hardware was
not available. All development, generation, refinement and evaluation reported in
this thesis were carried out on the machine specified in Table 1.1.

**Table 1.1: Hardware actually used**

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 2050, **4 GB VRAM** |
| CPU | AMD Ryzen 7 7435HS, 8 cores (AVX2; **no AVX-512**) |
| System memory | 16 GB |
| Storage | SSD |
| Operating system | Windows 11 |

This is roughly one sixth of the specified video memory and one quarter of the
specified system memory. Rather than treat the shortfall as a limitation to be
noted and set aside, this thesis treats it as a design constraint with
methodological consequences, because it determined the architecture of nearly
every component. Table 1.2 records that chain; each decision is developed in
Chapters 5 and 6.

**Table 1.2: Resource constraints and the design decisions they forced**

| Constraint | Decision | Consequence |
|---|---|---|
| 4 GB VRAM | Feed-forward image-to-3D generation (Shap-E) instead of SDS optimisation | Generation in minutes rather than hours; hallucinations still arise, so the research question is unchanged |
| 4 GB VRAM | Multimodal detector run as a 4-bit quantised model on the CPU | Same model family as the reference implementation at a feasible footprint; substantially slower, so views are subsampled |
| 4 GB VRAM | Serialised GPU access for generation | Concurrent jobs queue instead of thrashing; two simultaneous runs would exceed VRAM and neither would complete |
| No C++/CUDA toolchain | Differentiable renderer written in pure PyTorch | Compiled rasterisers unavailable; soft rasterisation with pixel chunking used instead |
| No GPU guaranteed at evaluation time | Multi-view renderer written in pure NumPy | Headless rendering anywhere, including while the GPU is occupied by generation |
| AVX2-only CPU | Inference runtime version pinned | Later builds are compiled for AVX-512 and terminate on this processor |

The constraint that matters most for interpreting the results is the first: this
thesis evaluates a correction layer, not a generation method, and the quality of
the correction is upper-bounded by the quality of the generation it receives.
That boundary is examined directly in Chapter 7.

### 1.6.2 Software Requirements

The implementation is built entirely on open-source libraries, summarised in
Table 1.3. Two properties of this stack follow directly from Table 1.2: the
renderer and rasteriser are written in pure NumPy and pure PyTorch rather than
using compiled graphics libraries, and the multimodal detector is a quantised
build rather than a full-precision one.

**Table 1.3: Software stack**

| Category | Technology | Role in the AGD pipeline |
|---|---|---|
| Language | Python 3.10 | Implementation language throughout |
| 3D geometry | Trimesh | Mesh loading, topology analysis, normal computation |
| Rendering | NumPy (custom rasteriser) | Multi-view RGB, depth, normal, silhouette and edge buffers |
| Spectral analysis | SciPy | Sparse Laplacian construction and eigensolvers |
| Graph analysis | NetworkX | Connected components and topological invariants |
| Machine learning | PyTorch, PyTorch Geometric | Graph convolutional critic; differentiable renderer |
| Image guidance | CLIP, Stable Diffusion 1.5 | Photo-conditioned and diffusion-prior correction signals |
| Multimodal detection | LLaVA-v1.6 (4-bit, CPU) | Per-view semantic inspection |
| Web application | FastAPI, React | Interactive demonstration and live progress streaming |
| Evaluation | scikit-image, Matplotlib | Perceptual metrics and result figures |

### 1.6.3 Data Requirements

Three corpora are used. Ground-truth recovery experiments use **ModelNet10**,
solidified into watertight targets and then corrupted with controlled defects, so
that an independent ground truth exists. Component ablation uses **real generator
output** produced by this project's own pipeline, where no ground truth exists and
only topological outcomes are interpretable. A small set of **input photographs**
supports the qualitative and image-grounded experiments. The rationale for each
choice, and the biases each introduces, are set out in Chapter 7.

## 1.7 Structure of the Thesis

**Chapter 2 — Geometric Hallucination in Generative 3D Content** reviews prior
work chronologically and thematically, compares existing approaches in a
structured table, analyses their strengths and limitations, and formally defines
the research gap.

**Chapter 3 — Spectral and Topological Foundations for Mesh Quality Assessment**
studies the technology the research extends: spectral graph theory, algebraic
topological invariants and graph neural networks. It justifies the selection of
these tools, positions them within the artificial-intelligence body of knowledge,
sets out their theoretical foundations and limitations, and revisits the research
gap in technological terms.

**Chapter 4 — A Novel Approach to Geometrically Grounded Hallucination
Correction** is the core conceptual chapter. It names and introduces the
extension, states the hypothesis, and specifies inputs, outputs, processes,
users, features and technologies, demonstrating how the process addresses the
technological gap.

**Chapter 5 — Analysis and Design** converts the conceptual solution into a
system architecture, giving the top-level design, the rationale behind each
architectural decision, the data flow between modules, and the positioning of the
extended contribution.

**Chapter 6 — Implementation** explains how the architecture was realised,
covering the development environment, module-by-module implementation,
algorithms, pseudocode and representative code.

**Chapter 7 — Evaluation** presents the evaluation strategy, experimental setup,
datasets, metrics and results, including ground-truth recovery, component
ablation, baseline comparison, a cross-generator defect survey, and qualitative
cases, together with the threats to validity.

**Chapter 8 — Conclusion and Further Work** summarises the achievements
quantitatively, states the extent to which each objective was met, discusses
limitations and the problems encountered, and proposes further work.

## 1.8 Summary

This chapter introduced the problem of geometric hallucination in generative 3D
content: the tendency of systems supervised by 2D priors to produce assets that
appear correct in every rendered view while being structurally incoherent as
solids. It identified the limitation shared by existing mitigation strategies —
that score-space methods act before a surface exists and cannot repair one, while
multimodal methods discard spatial precision by routing detections through
natural language and then correct through image-space losses that cannot change
topology. It stated the four research objectives, defined the problem, and
established the motivation: improvements in visual quality neither entail nor
reveal improvements in geometric correctness, so an automated geometric audit is
required and its correction mechanism must be able to act on topology. The
proposed extension, Adversarial Geometric Distillation, was introduced as a
post-generation correction layer that keeps detection, grounding and correction
within the geometric domain. The chapter recorded the hardware and software
resources actually available and traced how the 4 GB memory constraint shaped
each major architectural decision. Chapter 2 now examines the prior work from
which this gap emerges.
