<div class="center">

**ADVERSARIAL GEOMETRIC DISTILLATION BASED  
MITIGATING HALLUCINATIONS IN 3D MODEL  
GENERATION**

N D G S Dissasekara

215519C

**Bachelor of Science Honours in Artificial Intelligence**

Department of Computational Mathematics

Faculty of Information Technology

University of Moratuwa

Sri Lanka

2026

</div>

<div class="center">

**Adversarial Geometric Distillation Based Mitigating  
Hallucinations in 3D Model Generation**

N D G S Dissasekara

215519C

Thesis submitted in partial fulfillment of the requirements for the

Research Project in Artificial Intelligence for the degree

of B.Sc. Hons in Artificial Intelligence

Department of Computational Mathematics

Faculty of Information Technology

University of Moratuwa

Sri Lanka

2026

</div>

# DECLARATION

I declare that this is my own work and this thesis/dissertation does not incorporate without acknowledgement any material previously submitted for a degree or diploma in any other University or Institute of higher learning and to the best of my knowledge and belief it does not contain any material previously published or written by another person except where the acknowledgement is made in the text. I retain the right to use this content in whole or part in future works (such as articles or books).

|            |       |
|:-----------|:------|
| Signature: | Date: |

The above candidate has carried out research for the undergraduate thesis/dissertation under my supervision. I confirm that the declaration made above by the student is true and correct.

Name of Supervisor: Prof. A.T.P. Silva

|                              |       |
|:-----------------------------|:------|
| Signature of the Supervisor: | Date: |

# DEDICATION

I dedicate this thesis to my family for their constant love, support, and encouragement, and to my supervisor for the invaluable guidance, patience, and expertise that made this research possible.

# ACKNOWLEDGEMENT

I would like to express my sincere gratitude to all those who supported and guided me throughout the completion of this research. First and foremost, I extend my heartfelt thanks to my supervisor for the invaluable guidance, continuous encouragement, patience, and insightful feedback provided throughout this study. Their support and mentorship played a vital role in shaping both the direction and the quality of this research.

I would also like to thank the lecturers and academic staff of the Department of Computational Mathematics, Faculty of Information Technology, University of Moratuwa, for their knowledge, guidance, and academic support. My sincere appreciation also goes to my friends and colleagues for their encouragement and support during this journey. Finally, I am deeply grateful to my family for their unconditional love, understanding, and constant encouragement, which gave me the strength and motivation to complete this work.

# ABSTRACT

Generative systems that synthesize three-dimensional assets from a single photograph or a written prompt have become practical, but the objectives that train them are defined entirely in two-dimensional pixel space. A prior learned from images carries no explicit representation of three-dimensional structure, so a generated object can be individually plausible in every rendered view while being incoherent as a solid. Such invented structure is termed a geometric hallucination, and it appears as duplicated frontal features, floating disconnected fragments, spurious handles and tunnels through surfaces that should be closed, and shells buried entirely inside the visible surface.

The research gap is one of mechanism rather than of degree. Methods that reshape the guidance signal act before any explicit surface exists, and therefore reduce the probability of a hallucination without providing any means of repairing one already produced. Methods that add multimodal supervision inspect rendered views with a large multimodal model and return the result as a natural-language negative prompt, which collapses a spatially localized observation into a text string and discards the coordinates of the defect; the correction that follows is applied as an image-space loss, and no image-space loss can alter the number of connected components or the genus of a mesh. The defect class that remains is therefore precisely the class the existing mechanisms cannot reach.

This thesis proposes Adversarial Geometric Distillation, a post-generation correction layer that keeps the entire detect-and-correct cycle inside the geometric domain. The hypothesis is that geometric hallucinations are corrected more effectively when both detection and correction are expressed as spatial quantities on the mesh rather than mediated through a semantic or image-space channel. The system takes a generated mesh, and optionally the photograph that conditioned it, and returns a corrected mesh together with a quantitative audit of its topological and spectral properties. It analyzes the mesh with spectral graph theory and algebraic topology, scores every vertex with a geometry-only critic, maps per-view evidence back onto the vertices each view can actually see through a visibility test, and applies a bounded refinement in which a structural repair stage precedes geometric smoothing because vertex movement provably cannot change the number of components or the genus. A preservation guard rejects any iteration that does not improve upon leaving the mesh untouched. Positioned within the artificial-intelligence body of knowledge, the work sits at the intersection of generative modeling, geometric deep learning, and computational topology. It contributes a graph-convolutional critic that supplies per-vertex spatial supervision where prior systems supplied only global or linguistic signals, and it demonstrates that a learned critic and a classical topological audit can be composed into a single closed correction loop.

Evaluation follows two complementary designs that avoid measuring the loop against its own objective. A ground-truth recovery experiment corrupts watertight solids with controlled defects and measures how much of the true shape is recovered; volumetric re-extraction improved surface accuracy by a median of thirty-four percent over the corrupted input, halved the worst-case surface error relative to surface-local repair, and produced closed correct-topology meshes where surface-local repair produced none. A component-wise ablation on real generator output isolated the contribution of each stage, and a survey of sixty-eight raw generations across three generators established that a commercial service removes the visible defect class almost entirely while showing no advantage on the invisible one. A locally deployed multimodal detector was measured and found to return a constant severity irrespective of mesh condition, a negative result that is reported in full because it independently motivates the geometry-first architecture adopted here. The work concludes that spatially grounded geometric feedback is both necessary and achievable for reliable correction of generated three-dimensional assets, and that topological correctness, not surface accuracy, is the axis on which such correction should be judged.

**Keywords:** Generative artificial intelligence, geometric hallucination, three-dimensional model generation, mesh refinement, spectral graph theory, algebraic topology, graph neural networks

# LIST OF ABBREVIATIONS

| **Abbreviation** | **Description**                         |
|:-----------------|:----------------------------------------|
| 2D               | Two-Dimensional                         |
| 3D               | Three-Dimensional                       |
| AGD              | Adversarial Geometric Distillation      |
| API              | Application Programming Interface       |
| AVX              | Advanced Vector Extensions              |
| BCE              | Binary Cross-Entropy                    |
| CAD              | Computer-Aided Design                   |
| CD               | Chamfer Distance                        |
| CLIP             | Contrastive Language-Image Pre-training |
| CPU              | Central Processing Unit                 |
| CUDA             | Compute Unified Device Architecture     |
| DDIM             | Denoising Diffusion Implicit Model      |
| GAN              | Generative Adversarial Network          |
| GCN              | Graph Convolutional Network             |
| GGUF             | GPT-Generated Unified Format            |
| GNN              | Graph Neural Network                    |
| GPU              | Graphics Processing Unit                |
| GSO              | Google Scanned Objects                  |
| GT               | Ground Truth                            |
| HD95             | 95th-Percentile Hausdorff Distance      |
| IoU              | Intersection over Union                 |
| LMM              | Large Multimodal Model                  |
| MSE              | Mean Squared Error                      |
| NCS              | Normal Consistency Score                |
| NeRF             | Neural Radiance Field                   |
| PBR              | Physically Based Rendering              |
| RAM              | Random Access Memory                    |
| ReLU             | Rectified Linear Unit                   |
| SDF              | Signed Distance Function                |
| SDS              | Score Distillation Sampling             |
| SSE              | Server-Sent Events                      |
| SSIM             | Structural Similarity Index Measure     |
| VLM              | Vision-Language Model                   |
| VRAM             | Video Random Access Memory              |
| VSD              | Variational Score Distillation          |

# LIST OF APPENDICES

| **Appendix** | **Description**                                           |
|:-------------|:----------------------------------------------------------|
| Appendix A   | Commands for Reproducing the Reported Results             |
| Appendix B   | Per-Mesh Ground-Truth Recovery Results                    |
| Appendix C   | Extended Implementation Detail and Configuration Defaults |
| Appendix D   | User Guide for the Interactive Web Application            |

# Introduction

## Introduction

Generative artificial intelligence has made the automatic creation of three-dimensional (3D) content practical, with applications across virtual and augmented reality, gaming, architectural visualization, e-commerce and digital media. The foundation of this progress was Neural Radiance Fields , which demonstrated that complex 3D scenes could be represented as continuous volumetric functions learned entirely from two-dimensional (2D) observations. DreamFusion extended that idea into generative territory through Score Distillation Sampling (SDS), using a pre-trained 2D diffusion model as the supervisory signal for optimizing a 3D representation, and thereby enabling zero-shot generation without any 3D training data. Subsequent systems improved resolution, material disentanglement and sample diversity , and a parallel family of feed-forward models learned to emit 3D structure directly from a single image or prompt in seconds rather than hours .

A limitation persists across both families. The supervisory signal is defined in 2D pixel space, and a 2D prior has no explicit representation of 3D geometry or topology. Consequently a generated object may be individually plausible in every rendered view while being structurally incoherent as a solid. This failure mode is termed a geometric hallucination, structure the generator invented rather than inferred. Characteristic instances include the Janus artifact of duplicated frontal features, floating disconnected fragments, spurious handles and tunnels that pass through a surface which should be closed, and interior shells hidden entirely within the visible surface.

Existing mitigation strategies fall into two groups, and both stop short of correcting geometry. The first modifies the guidance signal upstream of the 3D representation, reshaping the diffusion score so that the optimization is less likely to converge on an inconsistent solution . Because these methods act before any explicit surface exists, they reduce the probability of a hallucination without providing any mechanism to repair one that has already been produced. The second group introduces multimodal supervision. Hallo3D inspects rendered views with a large multimodal model (LMM) and feeds the result back into generation as an enhanced negative prompt. This is the closest prior work to the present research, and its limitation is architectural rather than incidental. Routing a detection through natural language collapses a spatially localized observation into a text string, discarding the coordinates of the defect, and the correction that follows is applied as an image-space loss, which cannot alter the component count or genus of a mesh.

This thesis proposes Adversarial Geometric Distillation (AGD), a post-generation correction layer that closes this gap by keeping the entire detect-and-correct cycle inside the geometric domain. AGD analyzes a finished mesh using spectral graph theory and algebraic topology, localizes anomalous structure to individual vertices through a projection-based grounding mechanism that bypasses the natural-language channel entirely, and applies a bounded, guarded refinement that edits only the implicated regions. This chapter states the objectives, defines the problem, establishes the motivation, outlines the proposed approach, records the resources available, and describes how the remainder of the thesis is organized.

## Objectives

The research pursues four objectives.

1.  Conduct a critical review of the literature on geometric hallucination in generative 3D models, tracing how the evolution from volumetric neural fields to score-distilled and feed-forward generation produced specific classes of topological and structural error, and establishing which classes remain unaddressed.

2.  Perform an in-depth study of the relevant technology and define the research gap, covering spectral graph theory, algebraic topological invariants, graph neural networks and multimodal detection, in order to identify precisely which technological capability is missing rather than merely which results are imperfect.

3.  Design and develop an extension that bridges the research gap, the AGD framework, integrating a per-vertex geometric critic with a guarded refinement loop so that hallucination detections are expressed as spatial quantities and consumed directly as spatial corrections.

4.  Evaluate the extension’s contribution to the artificial-intelligence body of knowledge, using ground-truth recovery experiments on controlled corruptions, component-wise ablation on real generator output, and comparison against reproduced baseline conditions, reporting topological and surface-accuracy metrics with appropriate statistical treatment.

## Problem in Brief

Contemporary generative 3D systems produce assets that are visually convincing yet geometrically unreliable, because the objectives that drive them are defined in 2D pixel space and carry no explicit understanding of 3D structure or topology. The resulting artefacts are not cosmetic. A mesh with spurious handles cannot be cleanly simplified, a mesh with floating fragments cannot be used in a physics simulation, and a non-watertight mesh cannot be manufactured.

Existing mitigation methods provide only partial solutions. Score-space interventions act before a surface exists and therefore cannot repair a generated mesh. Multimodal approaches such as Hallo3D can perceive that a rendering looks wrong, but express that perception as natural language and act on it through an image-space loss, which is provably incapable of changing the component count or genus of a mesh. Vertex movement alone cannot alter topological invariants.

The central problem this research addresses is therefore how hallucination detection can be transformed into direct, spatially grounded geometric feedback that supports precise and reliable correction of an already-generated 3D asset.

## Background and Motivation

Progress in generative 3D has been rapid. NeRF established learned volumetric representation; DreamFusion made generation possible without 3D supervision; Magic3D , Fantasia3D and ProlificDreamer improved resolution, material disentanglement and sample diversity; 3D Gaussian Splatting transformed rendering speed; and feed-forward systems such as Point-E , Shap-E and Zero-1-to-3 reduced generation time from hours to seconds. Commercial services now deliver textured assets from a single photograph in under a minute.

The motivation for this research is an observation that survives all of that progress. Improvements in visual quality do not entail improvements in geometric correctness, and increasingly they conceal geometric error rather than remove it. A measurement conducted as part of this work across 80 raw generator outputs (Chapter <a href="#ch:evaluation" data-reference-type="ref" data-reference="ch:evaluation">7</a>) found that a commercial image-to-3D service eliminated floating fragments almost entirely relative to an open local generator, while showing no advantage on spurious handles, the defect class that a textured render is least able to reveal. An asset can therefore be inspected visually, judged acceptable, and still be topologically unusable.

This has two consequences that together define the opportunity. First, visual inspection is not a sufficient quality criterion for generated 3D geometry, so an automated geometric audit is required. Second, because the residual defects are topological rather than appearance-based, the correction mechanism must be able to change topology, which image-space losses cannot do. The gap is thus not merely that existing methods correct imperfectly, but that the dominant remaining defect class lies outside the reach of the mechanisms they employ.

The four defect classes addressed by this research are shown on real generator output in Figure <a href="#fig:fig_1_1_defect_taxonomy" data-reference-type="ref" data-reference="fig:fig_1_1_defect_taxonomy">1.1</a>. Two of them, spurious handles and interior shells, are all but invisible in a rendered view, and that observation is the one from which the entire architecture of this work follows.

<figure><img src="figures/fig_1_1_defect_taxonomy.png" id="fig:fig_1_1_defect_taxonomy" style="width:92.0%" alt="The four classes of geometric hallucination addressed by this research, shown on real generator output." /><figcaption aria-hidden="true">The four classes of geometric hallucination addressed by this research, shown on real generator output.</figcaption></figure>

## Novel Approach to Mitigating Geometric Hallucinations in Generated 3D Assets

This research proposes Adversarial Geometric Distillation as a post-generation correction layer that operates entirely within the geometric domain.

The central hypothesis is that geometric hallucinations can be corrected more effectively when detection and correction are both expressed as spatial quantities on the mesh, rather than mediated through a semantic or image-space channel.

Three commitments distinguish the approach. Detection is geometry-native. A critic scores every vertex from connectivity, edge-length, curvature and component-membership statistics, without consulting any image. Grounding is projective rather than linguistic. Per-view evidence is mapped back onto the vertices each view can actually see, through a visibility test, producing a per-vertex weight map that preserves the location of the defect. Correction is structural before it is geometric. Because vertex movement provably cannot change component count or genus, a topology repair stage precedes the smoothing optimization, and a geometry-preservation guard ensures that no iteration is accepted unless it improves on doing nothing.

The term adversarial is used in this thesis in a specific and limited sense. A critic scores the mesh, refinement responds, and the cycle repeats. It denotes this critic-versus-refinement feedback structure, not GAN-style min-max training against a generator. This distinction is stated here because it is load-bearing for how the contribution should be assessed, and it is developed formally in Section <a href="#sec:terminology" data-reference-type="ref" data-reference="sec:terminology">3.4</a>.

AGD is evaluated on image-to-3D generators, in which a single photograph conditions the output. The hallucination mechanism it targets, geometry driven by 2D priors without explicit 3D supervision, is shared with text-to-3D SDS pipelines, and the correction layer makes no assumption about how its input mesh was produced. Because it acts after generation, it is additionally applicable to closed commercial services whose optimization loop is inaccessible, a class of generator that upstream methods such as Hallo3D structurally cannot reach.

## Resource Requirements

### Hardware Requirements

The project proposal specified a workstation-class accelerator of the RTX 3090/4090 or A100 family with at least 24 GB of video memory. That hardware was not available. All development, generation, refinement and evaluation reported in this thesis were carried out on the machine specified in Table <a href="#tab:hardware" data-reference-type="ref" data-reference="tab:hardware">1.1</a>.

<div id="tab:hardware">

| **Component**    | **Specification**                                  |
|:-----------------|:---------------------------------------------------|
| GPU              | NVIDIA GeForce RTX 2050, **4 GB VRAM**             |
| CPU              | AMD Ryzen 7 7435HS, 8 cores (AVX2; **no AVX-512**) |
| System memory    | 16 GB                                              |
| Storage          | Solid-state drive                                  |
| Operating system | Windows 11                                         |

Hardware actually used for all work reported in this thesis

</div>

This is roughly one sixth of the specified video memory and one quarter of the specified system memory. Rather than treat the shortfall as a limitation to be noted and set aside, this thesis treats it as a design constraint with methodological consequences, because it determined the architecture of nearly every component. Table <a href="#tab:constraints" data-reference-type="ref" data-reference="tab:constraints">1.2</a> records that chain; each decision is developed in Chapters <a href="#ch:design" data-reference-type="ref" data-reference="ch:design">5</a> and <a href="#ch:implementation" data-reference-type="ref" data-reference="ch:implementation">6</a>.

<div id="tab:constraints">

| **Constraint**                       | **Decision**                                                             | **Consequence**                                                                                                          |
|:-------------------------------------|:-------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------|
| 4 GB VRAM                            | Feed-forward image-to-3D generation (Shap-E) instead of SDS optimization | Generation in minutes rather than hours; hallucinations still arise, so the research question is unchanged               |
| 4 GB VRAM                            | Multimodal detector run as a 4-bit quantized model on the CPU            | Same model family as the reference implementation at a feasible footprint; substantially slower, so views are subsampled |
| 4 GB VRAM                            | Serialized GPU access for generation                                     | Concurrent jobs queue instead of thrashing; two simultaneous runs would exceed VRAM and neither would complete           |
| No C++/CUDA toolchain                | Differentiable renderer written in pure PyTorch                          | Compiled rasterizers unavailable; soft rasterization with pixel chunking used instead                                    |
| No GPU guaranteed at evaluation time | Multi-view renderer written in pure NumPy                                | Headless rendering anywhere, including while the GPU is occupied by generation                                           |
| AVX2-only CPU                        | Inference runtime version pinned                                         | Later builds are compiled for AVX-512 and terminate on this processor                                                    |

Resource constraints and the design decisions they forced

</div>

The constraint that matters most for interpreting the results is the first. This thesis evaluates a correction layer, not a generation method, and the quality of the correction is upper-bounded by the quality of the generation it receives. That boundary is examined directly in Chapter <a href="#ch:evaluation" data-reference-type="ref" data-reference="ch:evaluation">7</a>.

### Software Requirements

The implementation is built entirely on open-source libraries, summarized in Table <a href="#tab:software" data-reference-type="ref" data-reference="tab:software">1.3</a>. Two properties of this stack follow directly from Table <a href="#tab:constraints" data-reference-type="ref" data-reference="tab:constraints">1.2</a>. The renderer and rasterizer are written in pure NumPy and pure PyTorch rather than using compiled graphics libraries, and the multimodal detector is a quantized build rather than a full-precision one.

<div id="tab:software">

| **Category**         | **Technology**              | **Role in the AGD pipeline**                               |
|:---------------------|:----------------------------|:-----------------------------------------------------------|
| Language             | Python 3.10                 | Implementation language throughout                         |
| 3D geometry          | Trimesh                     | Mesh loading, topology analysis, normal computation        |
| Rendering            | NumPy (custom rasterizer)   | Multi-view RGB, depth, normal, silhouette and edge buffers |
| Spectral analysis    | SciPy                       | Sparse Laplacian construction and eigensolvers             |
| Graph analysis       | NetworkX, SciPy             | Connected components and topological invariants            |
| Machine learning     | PyTorch, PyTorch Geometric  | Graph convolutional critic; differentiable renderer        |
| Image guidance       | CLIP , Stable Diffusion 1.5 | Photo-conditioned and diffusion-prior correction signals   |
| Multimodal detection | LLaVA-v1.6 (4-bit, CPU)     | Per-view semantic inspection                               |
| Web application      | FastAPI, React              | Interactive demonstration and live progress streaming      |
| Evaluation           | scikit-image, Matplotlib    | Perceptual metrics and result figures                      |

Software stack and the role of each component in the AGD pipeline

</div>

### Data Requirements

Three corpora are used. Ground-truth recovery experiments use ModelNet10 , solidified into watertight targets and then corrupted with controlled defects, so that an independent ground truth exists. Component ablation uses real generator output produced by this project’s own pipeline, where no ground truth exists and only topological outcomes are interpretable. A small set of input photographs supports the qualitative and image-grounded experiments. The rationale for each choice, and the biases each introduces, are set out in Chapter <a href="#ch:evaluation" data-reference-type="ref" data-reference="ch:evaluation">7</a>.

## Structure of the Thesis

Chapter <a href="#ch:literature" data-reference-type="ref" data-reference="ch:literature">2</a>, Geometric Hallucination in Generative 3D Content, reviews prior work chronologically and thematically, compares existing approaches in a structured table, analyzes their strengths and limitations, and formally defines the research gap.

Chapter <a href="#ch:technology" data-reference-type="ref" data-reference="ch:technology">3</a>, Spectral and Topological Foundations for Mesh Quality Assessment, studies the technology the research extends, namely spectral graph theory, algebraic topological invariants and graph neural networks. It justifies the selection of these tools, positions them within the artificial-intelligence body of knowledge, sets out their theoretical foundations and limitations, and revisits the research gap in technological terms.

Chapter <a href="#ch:approach" data-reference-type="ref" data-reference="ch:approach">4</a>, A Novel Approach to Geometrically Grounded Hallucination Correction, is the core conceptual chapter. It names and introduces the extension, states the hypothesis, and specifies inputs, outputs, processes, users, features and technologies, demonstrating how the process addresses the technological gap.

Chapter <a href="#ch:design" data-reference-type="ref" data-reference="ch:design">5</a>, Analysis and Design, converts the conceptual solution into a system architecture, giving the top-level design, the rationale behind each architectural decision, the data flow between modules, and the positioning of the extended contribution.

Chapter <a href="#ch:implementation" data-reference-type="ref" data-reference="ch:implementation">6</a>, Implementation, explains how the architecture was realized, covering the development environment, module-by-module implementation, algorithms, pseudocode and representative code.

Chapter <a href="#ch:evaluation" data-reference-type="ref" data-reference="ch:evaluation">7</a>, Evaluation, presents the evaluation strategy, experimental setup, datasets, metrics and results, including ground-truth recovery, component ablation, baseline comparison, a cross-generator defect survey, and qualitative cases, together with the threats to validity.

Chapter <a href="#ch:conclusion" data-reference-type="ref" data-reference="ch:conclusion">8</a>, Conclusion and Further Work, summarizes the achievements quantitatively, states the extent to which each objective was met, discusses limitations and the problems encountered, and proposes further work.

## Summary

This chapter introduced the problem of geometric hallucination in generative 3D content, the tendency of systems supervised by 2D priors to produce assets that appear correct in every rendered view while being structurally incoherent as solids. It identified the limitation shared by existing mitigation strategies, namely that score-space methods act before a surface exists and cannot repair one, while multimodal methods discard spatial precision by routing detections through natural language and then correct through image-space losses that cannot change topology. It stated the four research objectives, defined the problem, and established the motivation. Improvements in visual quality neither entail nor reveal improvements in geometric correctness, so an automated geometric audit is required and its correction mechanism must be able to act on topology. The proposed extension, Adversarial Geometric Distillation, was introduced as a post-generation correction layer that keeps detection, grounding and correction within the geometric domain. The chapter recorded the hardware and software resources actually available and traced how the 4 GB memory constraint shaped each major architectural decision. Chapter <a href="#ch:literature" data-reference-type="ref" data-reference="ch:literature">2</a> now examines the prior work from which this gap emerges.

# Geometric Hallucination in Generative 3D Content

## Introduction

Chapter <a href="#ch:introduction" data-reference-type="ref" data-reference="ch:introduction">1</a> argued that modern generative 3D systems produce assets that are visually appealing while still carrying geometric hallucinations: duplicated parts, floating components, spurious handles, and surfaces that are not closed. That concern emerges from the historical trajectory of the field itself. Neural scene representations such as NeRF made continuous 3D reconstruction practical, while score-distilled pipelines such as DreamFusion , Magic3D , Fantasia3D and ProlificDreamer transferred the power of large 2D priors into 3D generation without giving those priors any explicit understanding of topology or object integrity.

The literature therefore needs to be read not only as a sequence of quality improvements, but as a sequence of unresolved structural compromises. Recent systems such as Hallo3D acknowledge the limitation by introducing multimodal hallucination detection, yet they still convert spatial errors into textual feedback and then ask a 2D prior to interpret that feedback again. For a framework such as Adversarial Geometric Distillation (AGD), the relevant question is not which model produces sharper renders, but which class of method can detect, localize and correct structural defects in a way that is faithful to 3D geometry.

Accordingly, this chapter reviews prior work through an AGD-oriented lens. It first separates two distinct phenomena that share the name “3D hallucination”, because conflating them is the most common weakness in this literature. It then traces the chronological shift from explicit geometric representations to implicit fields and diffusion-guided generation, compares the major methods, critiques their strengths and weaknesses, examines the closest prior work at the level of mechanism, and finally states the unresolved research gap that motivates a closed-loop, spatially grounded refinement framework.

## Two Meanings of Three-Dimensional Hallucination

The word “hallucination” is applied in the 3D literature to two phenomena that share a name and a broad cause, but almost none of their methodology. Separating them is a precondition for reviewing the field coherently, and no existing paper draws the distinction explicitly.

Semantic 3D hallucination occurs when a multimodal model generates language that is inconsistent with a 3D scene, asserting that an object is present when it is not, or misdescribing its attributes. This is the subject of 3D-GRAND , which contributes a million-scale grounded dataset and the 3D-POPE evaluation protocol; of Peng *et al.* , who characterize the phenomenon in 3D vision-language models; of 3D-VCD , which suppresses it in embodied agents through contrastive decoding over deliberately corrupted input; and of DEAR , which addresses entity hallucination in radiology report generation. It is measured with language metrics, namely precision and recall over mentioned objects, ROUGE, and the rate at which a model answers “yes” to existence questions.

Geometric 3D hallucination occurs when a generative model synthesizes structure that has no support in the conditioning signal. This is the subject of Hallo3D and of the present work. It is measured with topological and surface metrics, namely connected components, genus, Chamfer distance, and watertightness.

The two share a cause, an over-reliance on learned priors where evidence is weak or absent, and nothing else. A method that reduces the rate at which a model falsely reports a chair in a room says nothing about whether a generated chair mesh has four spurious tunnels through its seat. This thesis addresses the geometric sense exclusively. Where the semantic literature is cited, it is cited for transferable protocol design (Section <a href="#sec:eval-vlm" data-reference-type="ref" data-reference="sec:eval-vlm">7.8</a>) rather than for shared results, and that borrowing is stated explicitly at the point of use.

## Chronological Review of Prior Work

### Early Development of Generative 3D Assets

The earliest data-driven approaches to 3D object generation operated directly on volumetric and point-cloud representations. Fan *et al.*  proposed a Point Set Generation Network that reconstructed 3D point clouds from single-view images using a multi-layer perceptron decoder, establishing the first end-to-end learned pipeline for 3D shape synthesis. While geometrically expressive, point clouds lack surface topology altogether. There is no notion of a connected component or a genus to be correct or incorrect, and they are incompatible with downstream rendering and simulation engines.

Voxel and implicit representations subsequently emerged as alternatives. Schwarz *et al.*  introduced VoxGRAF, which used sparse voxel grids for efficient 3D-aware image synthesis within a generative adversarial framework. The cubic memory complexity of voxel representations, however, limited achievable resolution. Concurrently, NeRF demonstrated that continuous volumetric scenes could be learned purely from posed 2D images through differentiable volume rendering, enabling high-fidelity view synthesis at the cost of per-scene optimization.

Zero-shot text-guided generation marked the first integration of large vision-language models with 3D synthesis. Dream Fields guided NeRF optimization using CLIP similarity between rendered views and text prompts, demonstrating that image-text models could serve as 3D supervision signals. Latent-NeRF introduced shape-guided generation by conditioning optimization on latent shape codes, improving geometric consistency relative to unconstrained CLIP-based approaches. Point-E and Shap-E then presented diffusion-based pipelines producing point clouds and implicit functions directly in seconds rather than hours, at the cost of coarser surface detail, a trade-off that is directly relevant to this thesis, because Shap-E is the generator used throughout the evaluation.

Figure <a href="#fig:fig_2_1_evolution_timeline" data-reference-type="ref" data-reference="fig:fig_2_1_evolution_timeline">2.1</a> summarizes this trajectory, and makes visible the divergence that motivates the research. Visual quality has risen steadily across the period, while geometric and topological correctness has not.

<figure><img src="figures/fig_2_1_evolution_timeline.png" id="fig:fig_2_1_evolution_timeline" style="width:92.0%" alt="Evolution of generative 3D technologies, and the point at which the geometry-blindness of 2D supervision becomes structural." /><figcaption aria-hidden="true">Evolution of generative 3D technologies, and the point at which the geometry-blindness of 2D supervision becomes structural.</figcaption></figure>

### Recent Developments and Persistent Failure Modes

Despite rapid progress, several failure modes characterize the current state of generative 3D, and each is a direct consequence of supervising 3D structure with a 2D objective.

The first is the Janus problem. SDS-based methods generate multi-faced artefacts because the 2D diffusion prior scores each rendered view independently, without enforcing any view-consistency constraint in 3D space . The second is geometric hallucination proper. Generated meshes contain floating components (*β*<sub>0</sub> &gt; 1), unintended topological handles (*g* &gt; 0), degenerate faces, and non-manifold edges, and critically, several of these cannot be detected from any single 2D view, a property established empirically in Section <a href="#sec:eval-vlm" data-reference-type="ref" data-reference="sec:eval-vlm">7.8</a>. The third is over-saturation and over-smoothing. SDS gradients produce over-saturated textures and geometrically over-smoothed surfaces, owing to the averaging effect of the expected gradient over the noise schedule . The fourth is mode collapse. Without appropriate score conditioning, SDS optimization converges to a single 3D configuration, a limitation addressed by ProlificDreamer’s variational formulation and by score-space techniques . The fifth is the semantic bottleneck in correction loops. Existing closed-loop approaches convert spatial 3D detections into natural-language prompts, discarding vertex-level spatial information in the process.

Mesh-native generation offers a partial escape. MeshGPT generates triangle meshes autoregressively with a decoder-only transformer, producing clean, compact topology by construction. It is trained on curated artist meshes rather than distilled from a 2D prior, so it avoids the failure mode entirely, but it inherits the coverage limits of its training corpus and does not address the enormous body of assets produced by score-distilled and feed-forward systems. Repairing existing output and generating clean output are complementary, not competing, objectives.

### Issues and Research Challenges

The most persistent challenge is that 2D priors are not intrinsically 3D-aware. DreamFusion-style pipelines converge to high-probability frontal solutions while under-constraining unseen regions, producing the Janus problem, mirrored faces, redundant limbs and structurally inconsistent reverse sides . Texture-oriented systems such as TextMesh improve appearance, yet inherit the underlying structural ambiguity because the optimization signal remains dominated by 2D image priors. Symmetry-aware architectures such as SYM3D improve 3D-awareness by exploiting structural regularity, but they encode a prior about a class of shapes rather than a validity constraint on the resulting surface.

From a geometric perspective these failures matter because they are not merely perceptual. They correspond to measurable defects in topology and mesh regularity. For a closed orientable surface the Euler characteristic and genus are related by
$$\\chi = V - E + F, \\quad g = \\frac{2 - \\chi}{2},
\\label{eq:euler-genus-intro}$$
where *V*, *E* and *F* are the counts of vertices, edges and faces. When hallucinations create extra handles, disconnected parts or duplicated structures, these invariants change even when a single rendered view still appears plausible. This is why AGD emphasizes geometric grounding rather than image-level quality assessment alone.

A second challenge arises when multimodal models are introduced as detectors. Hallo3D and vision-language backbones such as LLaVA make it possible to describe visible anomalies in natural language, but multimodal models can themselves hallucinate, omit subtle defects, or overstate spurious ones, a phenomenon documented across the semantic 3D literature . When the output of such a detector is converted into a negative prompt rather than a localized 3D constraint, the system creates a semantic bottleneck. Geometry is corrected indirectly through language rather than directly through spatial evidence.

## Comparative Analysis of Existing Methods

Table <a href="#tab:comparative" data-reference-type="ref" data-reference="tab:comparative">2.1</a> compares the principal methods along the axes that matter for this research, namely the underlying representation, the source of 3D supervision, whether any hallucination mitigation exists and of what kind, and whether the method can act on an already-generated asset.

<div id="tab:comparative">

| **Method**         | **Representation**    | **3D supervision**        | **Hallucination mitigation** | **Acts post-generation?**    |
|:-------------------|:----------------------|:--------------------------|:-----------------------------|:-----------------------------|
| Point-E            | Point cloud           | Diffusion                 | None                         | No                           |
| Shap-E             | Implicit function     | Diffusion                 | None                         | No                           |
| DreamFusion        | NeRF                  | SDS                       | None                         | No                           |
| Magic3D            | NeRF → DMTet          | SDS (coarse-to-fine)      | None                         | No                           |
| Fantasia3D         | DMTet + PBR           | SDS (disentangled)        | None                         | No                           |
| ProlificDreamer    | NeRF                  | VSD                       | Partial (diversity)          | No                           |
| Perp-Neg           | NeRF                  | SDS + negative prompt     | Janus (partial)              | No                           |
| Entropic SDS       | NeRF                  | SDS + entropy term        | Mode collapse                | No                           |
| TextMesh           | Mesh                  | SDS + mesh regularization | None                         | No                           |
| MeshGPT            | Mesh (autoregressive) | Supervised                | Clean by construction        | No                           |
| Hallo3D            | NeRF / mesh           | SDS + LMM feedback        | Semantic (language)          | No, acts *during* generation |
| **AGD (proposed)** | **Mesh**              | **Geometric energy**      | **Spatial (3D grounded)**    | **Yes**                      |

Comparative analysis of existing generative and mitigation methods

</div>

The final column is the one that separates this work from every row above it. Every listed mitigation strategy requires access to the generation process. None can be applied to a mesh that already exists, which, as Section <a href="#sec:eval-generator-survey" data-reference-type="ref" data-reference="sec:eval-generator-survey">7.7</a> demonstrates, is precisely the situation practitioners face when using closed commercial services.

## The Closest Prior Work, Hallo3D, at the Level of Mechanism

Because Hallo3D is the nearest neighbor to this research, it is examined here at the level of mechanism rather than described in outline.

Hallo3D comprises three modules, all of which operate during generation, inside the SDS loop. First, multi-modal hallucination detection feeds one rendered view together with a 3D-aware prompt to an LMM, and parses the response by regular expression into an enhanced negative prompt, a text string such as “multi-head, unnatural lighting, distorted color, long neck”. Second, prompt-enhanced re-consistency inverts the render to noise via DDIM, re-denoises it under that negative prompt to obtain a re-consistent image *x̂*<sub>0</sub>, and trains the 3D model on the loss ℒ<sub>*C**G*</sub> = 𝔼\[(*x̂*<sub>0</sub> − *x*<sub>0</sub>)\], which is a mean squared error in image space. Third, multi-view appearance alignment applies attention in which keys and values are drawn from a chosen focal view and queries from all views, aligning color and texture across viewpoints. The final objective is ℒ = ℒ<sub>*S**D**S*</sub> + *w* ℒ<sub>*C**G*</sub> with *w* = 0.1, and the correction term is introduced late in optimization and evaluated only every fourth iteration to bound its cost.

Table <a href="#tab:hallo3d-vs-agd" data-reference-type="ref" data-reference="tab:hallo3d-vs-agd">2.2</a> sets out the five differences that define the contribution of this thesis.

<div id="tab:hallo3d-vs-agd">

|                         | **Hallo3D**                                                            | **AGD (this work)**                                       |
|:------------------------|:-----------------------------------------------------------------------|:----------------------------------------------------------|
| When it acts            | **During** generation, inside the SDS loop                             | **After** generation, on a finished mesh                  |
| What it requires        | Access to the optimizer, the diffusion model and the 3D representation | Only the mesh, and optionally the conditioning photograph |
| Detection output        | A **text** negative prompt, parsed by regular expression               | **Per-vertex weights** that localize the defect           |
| Correction acts on      | 2D pixels (ℒ<sub>*C**G*</sub> is an image-space MSE)                   | **Mesh geometry and topology** directly                   |
| Can it change topology? | **No**, a pixel loss cannot alter genus or component count             | **Yes**, this is the purpose of the repair stage          |

Mechanism-level comparison between Hallo3D and the proposed AGD framework

</div>

Two observations follow, and both are load-bearing for this thesis.

The first concerns reach. Because Hallo3D acts inside the optimization loop, it cannot be applied to a mesh produced by a closed commercial service. There is no SDS loop to hook into, no negative prompt, and no access to the optimizer. Section <a href="#sec:eval-generator-survey" data-reference-type="ref" data-reference="sec:eval-generator-survey">7.7</a> reports that meshes from such a service carry a median absolute genus of 7.0, which means those defects lie in a region that Hallo3D’s approach structurally cannot reach, on the class of generator that practitioners actually use.

The second concerns capability. Since ℒ<sub>*C**G*</sub> is a mean squared error over images, and since no continuous deformation of vertex positions can change the Euler characteristic of a mesh, Hallo3D can correct appearance inconsistency, such as Janus faces or color drift, but cannot remove a tunnel. The topological results of Chapter <a href="#ch:evaluation" data-reference-type="ref" data-reference="ch:evaluation">7</a> therefore lie in a category the prior work does not address.

It is equally important to record where Hallo3D validates decisions taken independently in this work. Its detection module returns `None` when the detector cannot parse a structure, skipping the correction term entirely, on the stated grounds that this prevents further degrading images that are already of poor quality. That is precisely the rationale behind the generation quality gate described in Section <a href="#sec:quality-gate" data-reference-type="ref" data-reference="sec:quality-gate">5.6.1</a> and the self-rejection behavior of the geometry-preservation guard, that correction should not be attempted on input too degraded to correct. Similarly, Hallo3D reports that the quality of its results is inherently tied to the performance of the baseline generator, the same precondition finding that Section <a href="#sec:eval-qualitative" data-reference-type="ref" data-reference="sec:eval-qualitative">7.10</a> reaches independently. An examiner encountering that limitation in this thesis should read it as a property of the generation, detection and correction paradigm rather than as a defect of this implementation.

## Strengths and Limitations of Current Approaches

Score Distillation Sampling achieves high visual quality by leveraging the richness of pre-trained 2D diffusion priors. Its critical limitation is that the optimization objective is defined entirely in pixel space, so no geometric constraint prevents the optimizer from converging to topologically invalid configurations.

Score-space debiasing modifies the SDS gradient direction to discourage multi-view mode collapse. Perp-Neg decomposes the score gradient into perpendicular components, applying negative prompts to non-frontal views, as
∇ℒ<sub>perp-neg</sub> = ∇ℒ<sub>*S**D**S*</sub> − ∑<sub>neg</sub>*p**r**o**j*<sub>*ϵ̂*<sub>neg</sub></sub>∇ℒ<sub>*S**D**S*</sub>.
While effective at reducing Janus artefacts, these approaches operate upstream of the 3D representation and cannot detect or correct hallucinations that have already emerged in the geometry.

Hallo3D is the first framework to apply a detection loop to 3D hallucinations. Its strength is semantic recognition through LMM inspection. Its critical limitation, analyzed in Section <a href="#sec:hallo3d" data-reference-type="ref" data-reference="sec:hallo3d">2.5</a>, is the information loss inherent in converting spatial 3D structure into natural language and re-injecting it as a diffusion conditioning signal, a many-to-one lossy mapping that degrades the spatial precision of the correction.

Classical mesh repair approaches such as MeshFix and screened Poisson surface reconstruction do operate on finished meshes and can produce watertight output. They are, however, unconditional. They repair according to a fixed geometric criterion with no notion of which regions are suspect, no reference to the conditioning signal, and no mechanism for declining to act when the input does not need repair. AGD’s contribution relative to this family is selectivity, a critic that localizes, and a guard that refuses.

Laplacian mesh processing provides the theoretical foundation for the AGD refinement stage. The formulation of deformation as minimization of a quadratic energy
*E* = ∥**L****v**∥<sup>2</sup>  subject to position constraints
enables targeted, bounded mesh correction, but requires explicit specification of the spatial constraints, which is exactly what the AGD grounding module supplies.

## Summary of Issues

The reviewed methods reveal three convergent structural limitations.

1.  Geometry-blindness of the optimization objective. SDS and its variants define loss entirely in 2D pixel space, so no term penalizes topological invalidity.

2.  Absence of vertex-level correction signals. No prior method produces a spatially precise per-vertex correction gradient derived from 3D geometric analysis.

3.  Semantic bottleneck in the loop connecting detection to correction. Language-mediated feedback discards the spatial precision required for targeted geometric correction, and the correction channel that remains, an image-space loss, is incapable of altering topology.

A fourth limitation is architectural rather than technical. Every mitigation method reviewed requires access to the generation process, and therefore cannot be applied to the growing volume of assets produced by closed commercial services.

## Research Gap

### Definition of the Research Gap

A systematic examination of the literature supports the following formal statement of the research gap.

> No existing 3D generation or refinement framework implements a closed-loop feedback mechanism that (a) detects geometric hallucinations using spatially complete 3D metrics drawn from spectral graph theory and algebraic topology, (b) grounds those detections directly to individual mesh vertices without intermediate conversion to natural language, and (c) applies a spatially selective, theoretically bounded geometric correction, including correction of topology, using the resulting grounded vertex weights, on a mesh that has already been generated.

This gap is not a limitation of any specific implementation. It is a structural consequence of two design decisions taken across the field, namely the definition of SDS objectives in 2D pixel space, and the architectural choice in Hallo3D to use natural language as the spatial feedback channel.

The AGD framework is proposed as the principled response. It replaces the language channel with a direct numerical grounding mechanism, and augments appearance-based assessment with a geometry-aware energy term
*E*(**x**) = *λ* *L*<sub>*g**e**o*</sub> + (1 − *λ*) *D*
applied selectively at the vertex level through a weight map *w*<sub>*i*</sub>, preceded by a structural repair stage that acts on the topological invariants that Equation <a href="#eq:agd-energy-intro" data-reference-type="ref" data-reference="eq:agd-energy-intro">[eq:agd-energy-intro]</a> alone provably cannot change.

## Summary

This chapter reviewed the development of generative 3D content from explicit geometry and implicit fields through diffusion-guided synthesis, mesh-native modeling and multimodal correction. It first separated two distinct phenomena that share the name “3D hallucination”, restricting the scope of this thesis to the geometric sense and identifying what may legitimately be borrowed from the semantic literature. It then showed that although recent methods have improved resolution, semantics and diversity, they still cannot guarantee structural consistency, particularly under hidden viewpoints and topology-sensitive conditions. A mechanism-level examination of Hallo3D, the closest prior work, established two limitations that are architectural rather than incidental. It requires access to the generation loop, and its correction signal is an image-space loss that cannot alter topological invariants. The comparative analysis and the formal statement of the research gap make the motivation for AGD explicit. The field needs a refinement layer that transforms multi-view and geometric evidence into direct, spatially localized geometric correction on already-generated assets. Chapter <a href="#ch:technology" data-reference-type="ref" data-reference="ch:technology">3</a> now examines the technological foundations on which such a layer can be built.

# Spectral and Topological Foundations for Mesh Quality Assessment

## Introduction

Chapter <a href="#ch:literature" data-reference-type="ref" data-reference="ch:literature">2</a> established that geometric hallucinations remain an unresolved limitation of generative 3D systems, and identified the research gap as the absence of a closed-loop framework capable of translating hallucination detection into direct, spatially grounded geometric correction on an already-generated mesh.

This chapter presents the technological foundations on which such a framework can be built. It examines four bodies of knowledge, namely score-based generative modeling, spectral graph theory, algebraic topology, and graph neural networks, justifying the selection of each, positioning them within the artificial-intelligence body of knowledge, and setting out both their theoretical guarantees and their limitations. It then revisits the research gap in technological terms and establishes the basis for the conceptual design presented in Chapter <a href="#ch:approach" data-reference-type="ref" data-reference="ch:approach">4</a>.

## Overview of Existing Theory

### Score Distillation and Its Geometric Blindness

Score Distillation Sampling, introduced by DreamFusion , frames 3D generation as a variational optimization problem in which the gradient of a diffusion model’s score function is used to update the parameters *θ* of a differentiable 3D representation. The SDS gradient takes the form
$$\\nabla\_\\theta \\mathcal{L}\_{\\mathrm{SDS}} =
\\mathbb{E}\_{t,\\epsilon}\\!\\left\[
w(t)(\\hat{\\epsilon}\_\\phi(x\_t; y, t) - \\epsilon)
\\frac{\\partial x}{\\partial \\theta}
\\right\],
\\label{eq:sds}$$
where *ϵ̂*<sub>*ϕ*</sub> is the noise predicted by a pre-trained 2D diffusion model conditioned on prompt *y*, *x*<sub>*t*</sub> is a noised rendering of the current 3D representation, and *w*(*t*) is a noise-schedule weighting. Classifier-free guidance is normally applied to strengthen the conditioning signal.

Equation <a href="#eq:sds" data-reference-type="ref" data-reference="eq:sds">[eq:sds]</a> is elegant but geometrically unconstrained. Every term originates in a model trained on 2D image distributions, and no term encodes a 3D topological or structural constraint. ProlificDreamer extended SDS to Variational Score Distillation, modeling the 3D scene as a distribution rather than a point estimate; Score Jacobian Chaining derived a related formulation by chaining the score through the rendering Jacobian. Both inherit the same fundamental limitation. Neither the score function nor the variational objective operates on a 3D geometric representation.

The consequence, stated precisely, is that ℒ<sub>*S**D**S*</sub> contains no term that penalizes *g* &gt; 0, *β*<sub>0</sub> &gt; 1, non-manifold edges, or spectral irregularity. The optimizer is free to converge to configurations that maximize 2D image likelihood while violating every principle of geometric regularity.

### Spectral Graph Theory

Spectral graph theory provides the foundation for quantifying mesh structure through the algebraic properties of the graph Laplacian. For a mesh represented as a graph *G* = (*V*, *E*) with *n* vertices, the combinatorial Laplacian is
**L** = **D** − **A**,
where **D** is the diagonal degree matrix, *D*<sub>*i**i*</sub> = deg (*v*<sub>*i*</sub>), and **A** is the binary adjacency matrix. The eigenvalue spectrum of **L** encodes the intrinsic connectivity and geometric regularity of the mesh in a form invariant to isometric deformation.

The smallest eigenvalue is always *λ*<sub>1</sub> = 0, corresponding to the constant eigenvector. The second-smallest eigenvalue *λ*<sub>2</sub>, the Fiedler value or algebraic connectivity , is strictly positive if and only if the graph is connected, and its magnitude measures the robustness of that connectivity. A small Fiedler value indicates a narrow bottleneck or bridge between two densely connected subgraphs, while zero indicates full disconnection into separate components. This makes *λ*<sub>2</sub> a direct, continuous measure of exactly the defect that floating fragments produce.

The variance of the eigenvalue spectrum,
$$\\operatorname{Var}(\\lambda) =
\\frac{\\operatorname{trace}(\\mathbf{L}^2)}{n} -
\\left(\\frac{\\operatorname{trace}(\\mathbf{L})}{n}\\right)^{\\!2},
\\label{eq:eigenvariance}$$
encodes the degree of irregularity in vertex connectivity. A uniform mesh such as a regularly triangulated sphere yields near-zero variance, whereas a mesh with pathological protrusions, collapsed faces or extreme degree variation produces high variance.

A practical property makes this affordable at mesh scale. The quantities in Equation <a href="#eq:eigenvariance" data-reference-type="ref" data-reference="eq:eigenvariance">[eq:eigenvariance]</a> are computable from the trace identities
trace (**L**) = ∑<sub>*i*</sub>deg (*v*<sub>*i*</sub>),  trace (**L**<sup>2</sup>) = ∑<sub>*i*</sub>(deg (*v*<sub>*i*</sub>)<sup>2</sup> + deg (*v*<sub>*i*</sub>)),
which evaluate in *O*(\|*V*\| + \|*E*\|) time using sparse operations, without any eigendecomposition. A full spectrum is therefore never required for the variance term, only for the Fiedler value, which is obtained by a sparse partial eigensolver.

### Algebraic Topology

Algebraic topology extends spectral analysis with global structural invariants that are independent of the mesh’s embedding in space. The Euler characteristic
*χ* = *V* − *E* + *F*
is a topological invariant that, for a closed orientable surface, satisfies *χ* = 2 − 2*g*, where *g* is the genus, the number of topological handles. A genus-0 surface homeomorphic to a sphere has *χ* = 2; a torus has *χ* = 0 and *g* = 1.

The Betti numbers *β*<sub>0</sub>, *β*<sub>1</sub> and *β*<sub>2</sub> decompose the structure further, and each maps onto a distinct hallucination class as shown in Table <a href="#tab:betti" data-reference-type="ref" data-reference="tab:betti">3.1</a>.

<div id="tab:betti">

| **Metric**           | **Symbol**      | **Expected** | **Deviation indicates**                                        |
|:---------------------|:----------------|:-------------|:---------------------------------------------------------------|
| Connected components | *β*<sub>0</sub> | 1            | *β*<sub>0</sub> &gt; 1, floating fragments                     |
| Handles / loops      | *β*<sub>1</sub> | 0            | *β*<sub>1</sub> &gt; 0, spurious tunnels and bridges           |
| Enclosed voids       | *β*<sub>2</sub> | 1            | *β*<sub>2</sub> ≠ 1, interior shells or internal fragmentation |

Expected topological invariants for a well-formed solid object, and the hallucination class that each deviation signals

</div>

The theoretical guarantee this provides is significant for the present application. Because these invariants characterize shape type rather than embedding, a hallucination score built on them is robust to variations in scale, orientation and surface detail. It is also the reason a purely geometric correction, moving vertices, cannot repair them, a point developed in Section <a href="#sec:topology-unreachable" data-reference-type="ref" data-reference="sec:topology-unreachable">3.5.4</a>.

### Graph Neural Networks

Graph Convolutional Networks provide a principled mechanism for aggregating features from a vertex’s neighborhood. The propagation rule is
$$\\mathbf{H}^{(l+1)} = \\sigma\\!\\left(
\\tilde{\\mathbf{D}}^{-1/2}\\tilde{\\mathbf{A}}\\tilde{\\mathbf{D}}^{-1/2}
\\mathbf{H}^{(l)}\\mathbf{W}^{(l)}\\right),
\\label{eq:gcn}$$
where $\\tilde{\\mathbf{A}} = \\mathbf{A} + \\mathbf{I}$ is the adjacency matrix with self-loops and $\\tilde{\\mathbf{D}}$ its degree matrix.

The property that matters here is equivariance to graph isomorphism. The score assigned to a vertex depends on its geometric neighborhood, namely degree, edge lengths, local curvature and component membership, and not on its index or absolute position. A critic built this way therefore applies to meshes of arbitrary topology without alignment, registration, or per-mesh retraining, which is a precondition for operating on unseen generator output.

### Self-Distillation as Bounded Refinement

In the context of mesh refinement, self-distillation refers to an iterative procedure in which the original mesh serves simultaneously as the optimization anchor and as the reference for a smoothing loss. The anchor term
*D* = ∑<sub>*i*</sub>∥**v**<sub>*i*</sub>−**v**<sub>*i*</sub><sup>(0)</sup>∥<sup>2</sup>
penalizes drift from the original geometry, while the Laplacian term
*L*<sub>*g**e**o*</sub> = ∑<sub>*i*</sub>∥**v**<sub>*i*</sub> − mean (𝒩(*i*))∥<sup>2</sup>
promotes local regularity. The combined energy
*E*(**x**) = *λ* *L*<sub>*g**e**o*</sub> + (1 − *λ*) *D*,  *λ* ∈ \[0, 1\],
provides a controllable trade-off between smoothness and fidelity. This teacher-student structure prevents the optimizer from drifting arbitrarily far from the original geometry while still permitting targeted correction of hallucinated regions through the per-vertex weighting *w*<sub>*i*</sub>.

Two refinements of Equation <a href="#eq:lapterm" data-reference-type="ref" data-reference="eq:lapterm">[eq:lapterm]</a> are relevant. The uniform Laplacian weights all neighbors equally and is therefore sensitive to irregular triangulation; the cotangent Laplacian weights edge (*i*, *j*) by $\\tfrac{1}{2}(\\cot\\alpha\_{ij} + \\cot\\beta\_{ij})$, where *α*<sub>*i**j*</sub> and *β*<sub>*i**j*</sub> are the angles opposite the edge, and approximates the Laplace-Beltrami operator of the underlying surface far more faithfully. Taubin’s *λ* ∣ *μ* formulation additionally addresses the shrinkage that repeated Laplacian smoothing induces. Both are employed in the implementation described in Chapter <a href="#ch:implementation" data-reference-type="ref" data-reference="ch:implementation">6</a>.

## Positioning within the Artificial-Intelligence Body of Knowledge

The technologies above are drawn from four sub-fields, and the extension proposed in this thesis sits at their intersection.

Generative modeling contributes the problem and the failure mode. Diffusion models and their distillation into 3D define the class of artefact this work corrects, and the diffusion prior is additionally reused, as a frozen teacher, inside the correction loop.

Geometric deep learning contributes the critic. Graph convolution supplies a learned function on irregular mesh domains with the isomorphism-equivariance property established in Section <a href="#sec:gnn-theory" data-reference-type="ref" data-reference="sec:gnn-theory">3.2.4</a>, which is what allows a per-vertex anomaly score to generalize across meshes.

Computational geometry and topology contribute the audit. Spectral graph theory and simplicial homology supply invariants that are computable, meaningful and independent of viewpoint, and therefore capable of detecting defects that no rendering exposes.

Multimodal artificial intelligence contributes the detector that this work evaluates and, on the evidence of Section <a href="#sec:eval-vlm" data-reference-type="ref" data-reference="sec:eval-vlm">7.8</a>, declines to place on the critical path. That negative result is itself a contribution to the positioning. It establishes empirically that for the dominant defect class, view-based multimodal inspection is not a viable primary signal.

The composition is the novelty. Individually, each technology is established; the contribution is a closed loop in which a learned geometric critic and a classical topological audit jointly drive a bounded, guarded correction of an already-generated asset.

## Terminology and the Sense in Which This Work Is Adversarial

Because the term appears in the title of this thesis, its use is defined precisely here.

In the original formulation of Generative Adversarial Networks , a generator and a discriminator are trained jointly in a min-max game; the discriminator’s gradient drives the generator toward the data distribution, and the two networks co-adapt. Techniques for stabilizing that optimization are themselves a substantial literature .

The AGD framework adopts the architecture of adversarial feedback but not its training procedure, and the difference is threefold. There is no min-max optimization. The critic is not trained against the refinement stage, and the refinement stage is not trained at all, being instead a deterministic optimizer over vertex positions. There is no generator in the loop. AGD acts after generation, and the generator’s parameters are never updated, which is the property that lets it operate on closed commercial services. The learned critic, finally, is trained by regression, not by an adversarial objective. As described in Section <a href="#sec:impl-critic" data-reference-type="ref" data-reference="sec:impl-critic">6.4.3</a>, the graph convolutional critic is fitted to reproduce the heuristic critic’s continuous per-vertex score under a mean-squared-error loss.

What is retained is the critic-versus-refinement feedback structure. An external evaluator scores the artefact, the refinement responds to that score, the evaluator re-scores, and the cycle repeats until convergence or rejection. The term “adversarial” in this thesis denotes that structure and nothing more. The distinction is stated here rather than deferred because a reader who assumes GAN-style training will misjudge both the contribution and the limitations of the learned critic.

## Revisiting the Research Gap in Technological Terms

### The Absence of a Geometric Energy Term

The core theoretical deficiency of SDS-based methods is that ℒ<sub>*S**D**S*</sub> contains no geometric constraint. The gradient in Equation <a href="#eq:sds" data-reference-type="ref" data-reference="eq:sds">[eq:sds]</a> is derived entirely from a diffusion model whose probability distribution is defined over pixel space, not over the space of valid 3D manifolds. This is not a limitation of any particular implementation; it is a structural consequence of the objective’s domain.

### The Absence of Spatially Localized Signals

Score-space debiasing addresses mode collapse by modifying the gradient direction, but remains incapable of correcting geometric hallucinations because it operates upstream of any 3D representation. It reshapes the 2D gradient before it reaches the 3D optimizer, without ever examining the geometric state of the mesh being produced. View diversity in gradient space does not imply topological validity in mesh space.

### The Information Capacity of the Feedback Channel

Hallo3D introduced a detection layer that inspects the representation after rendering, but communicates its findings through natural language. The mapping from a spatial hallucination to a text negative prompt is a many-to-one lossy compression. The coordinates, the specific vertices involved, and the topological characterization of the artefact are all discarded. A diffusion model re-conditioned on such a prompt cannot recover that information, and the correction it applies is therefore diffuse rather than targeted.

Stated in terms of channel capacity, a per-vertex weight map carries \|*V*\| independent continuous values, for a typical generated mesh on the order of 10<sup>5</sup>, whereas a negative prompt carries a handful of discrete tokens drawn from a fixed defect vocabulary. The two are not comparable as spatial signals.

### Topology Is Unreachable by Vertex Motion

A final technological constraint deserves separate statement, because it determines the architecture of Chapter <a href="#ch:approach" data-reference-type="ref" data-reference="ch:approach">4</a>.

Let *M* = (*V*, *E*, *F*) be a triangulated surface and let *Φ*<sub>*t*</sub> be any continuous deformation of vertex positions. Because *Φ*<sub>*t*</sub> alters only the embedding **v** ∈ ℝ<sup>3\|*V*\|</sup> and leaves the simplicial complex (*V*, *E*, *F*) unchanged, the counts *V*, *E* and *F* are invariant under *Φ*<sub>*t*</sub>. By Equation <a href="#eq:euler" data-reference-type="ref" data-reference="eq:euler">[eq:euler]</a>, *χ* is therefore invariant, and hence so are the genus *g* and the component count *β*<sub>0</sub>.

The consequence is unconditional. No optimizer over vertex positions, whether Laplacian, gradient-descent, diffusion-guided or otherwise, can remove a spurious handle, delete a floating fragment, or close a surface. Any framework that seeks to correct topological hallucinations must include a stage that edits the simplicial complex itself. This is why the AGD pipeline places a structural repair stage before geometric refinement rather than relying on refinement alone, and it is the formal reason that image-space losses, including Hallo3D’s, cannot address this defect class.

## Rationale for the Extension

The rationale follows directly from the diagnosis above.

Spectral graph theory is selected as the primary detection framework because it captures mesh connectivity directly through the Laplacian spectrum, identifying disconnected components, spikes and structural irregularity without reference to any rendered view. Eigenvalue variance and the Fiedler value provide computationally efficient and geometrically meaningful indicators.

Algebraic topology complements it, because spectral analysis alone does not describe global structure. The Euler characteristic, genus and Betti numbers detect macro-level errors, such as multiple components and unwanted handles, that the spectrum characterizes only indirectly.

A graph-convolutional critic is included because spectral and topological metrics describe the mesh globally, while correction requires knowing where to act. The critic identifies the specific regions in which anomalous geometry occurs, producing the per-vertex weight map that grounding requires.

Self-distillation governs the correction. The Laplacian term promotes regularity while the anchor term preserves original structure, so refinement is selective and bounded rather than global and destructive.

Volumetric re-extraction is included because of Section <a href="#sec:topology-unreachable" data-reference-type="ref" data-reference="sec:topology-unreachable">3.5.4</a>. Since vertex motion cannot alter topology, a mechanism that rebuilds the simplicial complex is a logical necessity, not an optimization. Marching cubes over a repaired occupancy volume provides it.

Figure <a href="#fig:fig_3_1_spectral_signature" data-reference-type="ref" data-reference="fig:fig_3_1_spectral_signature">3.1</a> illustrates the combined effect of the spectral and topological measures described above, contrasting the signatures of a clean mesh and a hallucinated one.

<figure><img src="figures/fig_3_1_spectral_signature.png" id="fig:fig_3_1_spectral_signature" style="width:92.0%" alt="Spectral and topological signatures of clean versus hallucinated geometry." /><figcaption aria-hidden="true">Spectral and topological signatures of clean versus hallucinated geometry.</figcaption></figure>

## Characteristics of the Extension

The AGD extension is characterized by five properties.

1.  Geometry-completeness. Detection operates on the topological and spectral properties of the mesh rather than solely on rendered views, so structurally inconsistent regions are detected even when occluded or entirely invisible.

2.  Spatial precision. A vertex-level weight map *w*<sub>*i*</sub> ∈ \[*w*<sub>min</sub>, *w*<sub>max</sub>\] concentrates refinement on anomalous regions while valid geometry receives minimal modification.

3.  Theoretical boundedness. The anchor term of Equation <a href="#eq:anchor" data-reference-type="ref" data-reference="eq:anchor">[eq:anchor]</a>, together with *λ* ∈ \[0, 1\] and a hard per-step displacement clamp, constrains refinement and prevents geometric degeneration.

4.  Signal complementarity. Global discriminator signals based on topology and spectrum are combined with local per-vertex critic scores, enabling detection of both large-scale structural errors and fine local anomalies.

5.  Scalability in view density. Fibonacci-sphere sampling provides approximately uniform coverage for any *N*, so detection improves smoothly with the number of views rather than depending on a fixed canonical set.

## Limitations of the Underlying Technology

Intellectual honesty requires stating what these foundations cannot do.

Topological invariants are insensitive to magnitude. A one-voxel tunnel and a gaping hole both contribute *g* = 1. Genus counts defects; it does not measure their severity, so it must be paired with a surface metric.

Spectral metrics are sensitive to tessellation. Two meshes of identical shape but different triangulation yield different spectra. This is why the evaluation in Chapter <a href="#ch:evaluation" data-reference-type="ref" data-reference="ch:evaluation">7</a> treats topological measures as the method-agnostic headline and reports spectral quantities as secondary.

The cotangent Laplacian is numerically fragile. For a degenerate triangle with near-zero area, the cotangent of the opposite angle diverges. Robust implementations must clamp; the consequences of not doing so are documented in Section <a href="#sec:problems-encountered" data-reference-type="ref" data-reference="sec:problems-encountered">8.5</a>.

Graph convolution requires supervision that does not naturally exist. There is no corpus of meshes with per-vertex ground-truth hallucination labels. The consequences of this for the learned critic, and the resulting ceiling on its performance, are analyzed in Section <a href="#sec:impl-critic" data-reference-type="ref" data-reference="sec:impl-critic">6.4.3</a> and Section <a href="#sec:limitations" data-reference-type="ref" data-reference="sec:limitations">8.4</a>.

## Bridging the Research Gap with the Extension

The gap of Section <a href="#sec:gap-technological" data-reference-type="ref" data-reference="sec:gap-technological">3.5</a> has three components, and the extension addresses each with a specific mechanism.

The absence of a geometric energy term is addressed by a composite discriminator that defines an energy *E*<sub>*d**i**s**c*</sub> as a weighted combination of four topological and spectral penalties, given in Table <a href="#tab:penalties" data-reference-type="ref" data-reference="tab:penalties">3.2</a>. Each penalty is a function of the mesh’s adjacency structure alone, making *E*<sub>*d**i**s**c*</sub> a geometric energy defined directly on the 3D representation.

<div id="tab:penalties">

| **Penalty component** | **Symbol**                          | **Weight** | **Justification**                                                         |
|:----------------------|:------------------------------------|:-----------|:--------------------------------------------------------------------------|
| Connected components  | *P*<sub>*c**c*</sub>                | 25%        | Penalizes fragmented meshes                                               |
| Genus                 | *P*<sub>*g**e**n**u**s*</sub>       | 35%        | Weighted highest, since topological changes cannot be undone by smoothing |
| Eigenvalue variance   | *P*<sub>*v**a**r*</sub>             | 25%        | Penalizes high-frequency surface anomalies                                |
| Fiedler connectivity  | *P*<sub>*f**i**e**d**l**e**r*</sub> | 15%        | Flags severe bottlenecks while tolerating legitimate openings             |

Discriminator penalty components and their weights

</div>

The absence of spatially localized signals is addressed by the grounding module, which maps two signal sources onto individual vertices. The critic supplies per-vertex scores directly. Per-view severities are projected onto the vertices each camera can actually see, through a visibility test, and the maximum across views is accumulated per vertex. The resulting weight map scales the refinement update,
**v** ← **v** − *η*(*λ*∇*L*<sub>*g**e**o*</sub>+(1−*λ*)∇*D*) ⊙ **w**,
making the correction spatially localized at vertex resolution.

The reliance on a language feedback channel is addressed by eliminating it. Where a multimodal detector is used at all, its output is consumed as a numerical severity, never re-transmitted as text to any generative model. Spatial information flows from numerical detection through grounding to the vertex weight map and into the refinement gradient, without ever passing through a symbolic bottleneck.

The unreachability of topology by vertex motion (Section <a href="#sec:topology-unreachable" data-reference-type="ref" data-reference="sec:topology-unreachable">3.5.4</a>) is addressed by the structural repair stage, which edits the simplicial complex itself before any vertex-motion optimizer runs.

## Summary

This chapter established the technological foundations of the AGD framework. It showed that the research gap is not merely an implementation shortfall but a limitation in the theoretical design of existing methods. The SDS objective contains no geometric term, score-space methods act before geometry exists, and language-mediated feedback has insufficient spatial information capacity. It set out how spectral graph theory, algebraic topology, graph convolution and self-distillation together provide the basis for geometry-aware detection, spatially localized correction and bounded refinement, and positioned the extension at the intersection of generative modeling, geometric deep learning and computational topology. It defined precisely the limited sense in which this work is adversarial, and proved the constraint that shapes the entire architecture, namely that no optimizer over vertex positions can change a mesh’s topology, so structural repair must precede geometric refinement. It also recorded the limitations of these foundations, including the absence of natural per-vertex supervision for a learned critic. Chapter <a href="#ch:approach" data-reference-type="ref" data-reference="ch:approach">4</a> now converts these foundations into the conceptual design of the extension.

# A Novel Approach to Geometrically Grounded Hallucination Correction

## Introduction

Chapter <a href="#ch:technology" data-reference-type="ref" data-reference="ch:technology">3</a> established the technological foundations of the proposed framework and proved the constraint that shapes it. No optimizer over vertex positions can alter a mesh’s topology, so structural repair must precede geometric refinement. This chapter converts those foundations into a conceptual design.

It names and introduces the extension, states the hypothesis and its inspiration, specifies the inputs and outputs, describes the process workflow stage by stage, identifies the technologies employed, enumerates the features of the extension, and identifies its intended users. It closes by demonstrating explicitly how the process addresses each component of the research gap. This chapter is the conceptual blueprint; Chapter <a href="#ch:design" data-reference-type="ref" data-reference="ch:design">5</a> converts it into a system architecture and Chapter <a href="#ch:implementation" data-reference-type="ref" data-reference="ch:implementation">6</a> into code.

## The Extension, Adversarial Geometric Distillation

Adversarial Geometric Distillation (AGD) is a post-generation correction layer for three-dimensional assets. It accepts a finished mesh, audits it for geometric hallucination using spectral and topological analysis, localizes the implicated structure to individual vertices, and applies a bounded, guarded correction that acts on both topology and geometry.

Three commitments define it, and each is a direct response to a limitation identified in Chapter <a href="#ch:literature" data-reference-type="ref" data-reference="ch:literature">2</a>.

1.  Detection is geometry-native. A critic scores every vertex from connectivity, edge-length, curvature and component-membership statistics, without consulting any image. This addresses the geometry-blindness of pixel-space objectives and, critically, allows detection of defects that no rendering exposes.

2.  Grounding is projective, not linguistic. Where per-view evidence is used, it is mapped back onto the vertices each view can actually see through a visibility test, producing a per-vertex weight map that preserves the location of the defect. This eliminates the semantic bottleneck.

3.  Correction is structural before it is geometric. A topology repair stage precedes the smoothing optimizer, and a geometry-preservation guard rejects any iteration that does not improve upon leaving the mesh untouched. This addresses the unreachability result of Section <a href="#sec:topology-unreachable" data-reference-type="ref" data-reference="sec:topology-unreachable">3.5.4</a>.

## Hypothesis and Its Inspiration

### Statement of the Hypothesis

> Geometric hallucinations in generated three-dimensional assets can be corrected more effectively when both detection and correction are expressed as spatial quantities defined on the mesh, rather than mediated through a semantic or image-space channel; and such correction can be applied to an already-generated asset without any access to, or modification of, the generative model that produced it.

The hypothesis has two clauses, and they are separately testable. The first concerns effectiveness and is examined by the ground-truth recovery experiment and the component ablation of Chapter <a href="#ch:evaluation" data-reference-type="ref" data-reference="ch:evaluation">7</a>. The second concerns reach and is demonstrated by applying the framework to output from a closed commercial service whose optimization loop is inaccessible.

### Inspiration

Four converging observations motivate the hypothesis.

The first inspiration is the semantic bottleneck of Hallo3D . Hallo3D demonstrated that multimodal models can detect geometric hallucination, but showed that routing the correction through natural language imposes a lossy compression of spatial information. AGD inverts this. Detections are consumed as numerical quantities and projected immediately into vertex space, bypassing the language channel entirely.

The second inspiration is spectral completeness . The result that the Laplacian spectrum encodes the connectivity properties of a graph motivates the hypothesis that spectral and topological metrics suffice to characterize connectivity-based hallucinations, including those not visible in any rendered view. This is the property that makes a geometry-only critic viable.

The third inspiration is Laplacian mesh editing . The result that quadratic Laplacian energies support bounded, targeted deformation under position constraints motivates the hypothesis that geometric refinement can be simultaneously selective, confined to implicated vertices, and safe, bounded by the anchor term.

The fourth inspiration is isomorphism equivariance of graph convolution . The equivariance of GCN propagation motivates the hypothesis that a critic trained on one set of meshes generalizes to meshes of arbitrary topology, making the approach applicable without per-mesh retraining.

## Inputs and Outputs of the Extension

### Inputs

Table <a href="#tab:inputs" data-reference-type="ref" data-reference="tab:inputs">4.1</a> specifies the inputs. Note that there is no text prompt. The system operates on a mesh, and where a conditioning signal is available it is the photograph from which that mesh was reconstructed. This is a deliberate consequence of the image-to-3D framing established in Section <a href="#sec:novel-approach" data-reference-type="ref" data-reference="sec:novel-approach">1.5</a>.

<div id="tab:inputs">

| **Input**            | **Format**                     | **Source**           | **Description**                                                                                                |
|:---------------------|:-------------------------------|:---------------------|:---------------------------------------------------------------------------------------------------------------|
| 3D mesh              | `.obj`, `.ply`, `.stl`, `.off` | Generator or dataset | The mesh to be audited and corrected. May contain geometric hallucinations. *Required.*                        |
| Reference photograph | `.png`, `.jpg`                 | User                 | The image that conditioned generation. Enables image-grounded detection and silhouette correction. *Optional.* |
| `num_views` *N*      | Integer (default 8)            | Configuration        | Number of camera positions for multi-view rendering                                                            |
| `view_method`        | `fibonacci` \| `grid`          | Configuration        | Camera distribution strategy                                                                                   |
| `outer_iters`        | Integer (default 5)            | Configuration        | Number of outer refinement iterations                                                                          |
| `lambda_geo` *λ*     | Float  ∈ \[0, 1\]              | Configuration        | Trade-off between Laplacian smoothness and the distillation anchor                                             |
| `voxel_repair`       | Boolean                        | Configuration        | Enables volumetric re-extraction in the repair stage                                                           |
| `max_geometry_loss`  | Float (default 0.12)           | Configuration        | Guard threshold, the fraction of surface area an iteration may lose before rejection                           |

Inputs to the AGD extension

</div>

### Outputs

Table <a href="#tab:outputs" data-reference-type="ref" data-reference="tab:outputs">4.2</a> specifies the outputs. The framework is deliberately an audit as well as a corrector, and the quantitative report is a first-class output, because Section <a href="#sec:eval-generator-survey" data-reference-type="ref" data-reference="sec:eval-generator-survey">7.7</a> establishes that visual inspection is not a sufficient quality criterion.

<div id="tab:outputs">

| **Output**            | **Format** | **Description**                                                                                  |
|:----------------------|:-----------|:-------------------------------------------------------------------------------------------------|
| Corrected mesh        | `.obj`     | The refined asset, or the unmodified input if no iteration improved upon it                      |
| Quantitative audit    | JSON       | Components, genus, Euler characteristic, spectral irregularity, watertightness, before and after |
| Iteration history     | JSON       | Per-iteration score, metrics, guard decision and acceptance status                               |
| Rendered views        | PNG        | RGB, depth, normal, silhouette and edge buffers per camera                                       |
| Per-vertex weight map | Array      | The grounded localization used to drive correction                                               |

Outputs of the AGD extension

</div>

## Process Workflow of the Extension

The pipeline operates as a closed loop of six stages, illustrated in Figure <a href="#fig:fig_4_1_pipeline" data-reference-type="ref" data-reference="fig:fig_4_1_pipeline">4.1</a>. Stages 2 to 6 repeat for each outer iteration; stage 1 runs once by default, for reasons given below.

<figure><img src="figures/fig_4_1_pipeline.png" id="fig:fig_4_1_pipeline" style="width:92.0%" alt="The six-stage AGD correction loop, showing the feedback path and the guard’s rollback route." /><figcaption aria-hidden="true">The six-stage AGD correction loop, showing the feedback path and the guard’s rollback route.</figcaption></figure>

### Stage 1, Topology Repair

The mesh is first corrected structurally. This stage exists because of Section <a href="#sec:topology-unreachable" data-reference-type="ref" data-reference="sec:topology-unreachable">3.5.4</a>. Smoothing provably cannot change component count or genus, so a framework relying on refinement alone can never remove a floater or close a tunnel.

Three sub-stages run in order. Volumetric re-extraction voxelizes the surface, applies a morphological closing, flood-fills to a solid, optionally carves the volume with the reference photograph’s silhouette, and re-extracts a single watertight outer shell by marching cubes . This is the only mechanism in the framework capable of removing an interior shell, because a shell hidden inside the surface casts no silhouette and is therefore invisible to every view-based detector. Floater removal discards connected components below a size threshold, always retaining the largest. Hole filling closes boundary loops, and is disabled by default so that legitimate openings are preserved.

Because volumetric re-extraction is a rewrite rather than an edit, its result is sanity-checked. A mesh whose surface area falls outside a bounded ratio of the input’s is rejected as a failed re-extraction, typically indicating a voxel resolution too coarse for a thin-walled object, and the pipeline falls back to surface-local repair. This self-rejection behavior is measured in Section <a href="#sec:eval-gt" data-reference-type="ref" data-reference="sec:eval-gt">7.5</a>.

Repair runs once, at iteration 0, because it is a rewrite of the structure rather than an incremental improvement; repeating it would repeatedly discard the refinement performed since.

### Stage 2, Multi-View Rendering

Camera positions are distributed on the viewing sphere by the Fibonacci-sphere construction,
$$\\phi\_i = \\arccos\\!\\left(1 - \\frac{2(i + 0.5)}{N}\\right), \\quad
\\theta\_i = \\frac{2\\pi i}{\\varphi\_{\\text{gold}}}, \\quad
\\varphi\_{\\text{gold}} = \\frac{1 + \\sqrt{5}}{2},
\\label{eq:fibonacci}$$
which gives approximately uniform coverage for any *N* without a preferred axis. An azimuth/elevation grid is available as an alternative when systematic coverage of specific angles is required.

Each camera produces five buffers, namely Phong-shaded RGB; perspective-correct depth via 1/*z* interpolation; a per-pixel barycentrically interpolated normal map; a binary silhouette mask; and an edge/curvature map derived from depth-gradient thresholding. The renderer is a software rasterizer requiring no GPU and no display server, a decision whose rationale is given in Table <a href="#tab:constraints" data-reference-type="ref" data-reference="tab:constraints">1.2</a>.

### Stage 3, Detection

A set of independent detectors consumes the rendered views and emits a severity in \[0, 1\] per view. Detectors are individually toggleable, which makes an ablation a configuration change rather than a code change.

The first detector is consistency, an angularly weighted all-pairs appearance disagreement. Views that disagree with their angular neighbors, where appearance ought to be similar, are flagged. The second is Janus detection, the similarity between near-opposite views after horizontal mirroring. Anomalously high mirrored similarity is the signature of the duplicated-front artefact. The third is depth anomaly, the density of internal depth discontinuities plus silhouette fragmentation, both signatures of floating geometry. The fourth is image reference, the CLIP similarity between rendered views and the conditioning photograph. This is the only detector that consults the target rather than the mesh’s self-consistency. The fifth, optional, detector is multimodal, a locally deployed LLaVA inspection of subsampled views.

Detector outputs are combined by maximum fusion into a single per-view severity map and a global bias. The image-reference detector is deliberately excluded from the fused per-view map, because a whole-image similarity has no per-vertex locality; it contributes only a global correction weight. The empirical justification for that decision, and for treating the multimodal detector as optional rather than central, is given in Section <a href="#sec:eval-vlm" data-reference-type="ref" data-reference="sec:eval-vlm">7.8</a>.

### Stage 4, Geometric Grounding

Grounding is the point at which the framework’s central claim is realized. View evidence and geometric evidence are fused into a single spatial quantity.

The critic produces a per-vertex anomaly score directly. The heuristic form combines four features,
$$s(v\_i) = \\frac{
  w\_d z\_{\\deg}(v\_i) + w\_\\ell z\_{\\mathrm{len}}(v\_i)
+ w\_c a\_{\\mathrm{curv}}(v\_i) + w\_f a\_{\\mathrm{comp}}(v\_i)}
{w\_d + w\_\\ell + w\_c + w\_f},
\\label{eq:critic-score}$$
where *z*<sub>deg</sub> and *z*<sub>*l**e**n*</sub> are *z*-scores of vertex valence and mean incident edge length, *a*<sub>*c**u**r**v*</sub> measures deviation of the vertex normal from the mean neighbor normal, and *a*<sub>*c**o**m**p*</sub> approaches unity for vertices on small disconnected components. The learned form consumes the same four features through two rounds of graph message passing, so that a vertex’s score also depends on its neighbors’ raw signals.

Per-view severities are mapped to vertices by projection with a visibility test. For each view, vertices are rasterized into a depth buffer, and only those that the camera can actually see receive that view’s severity. The maximum across views is accumulated per vertex. This replaces the directional heuristic of selecting vertices whose normals face the camera with an actual occlusion test, which matters because a dense scan otherwise assigns severity to vertices hidden behind the surface.

The two signals are combined into the final weight map. The critic’s scores are thresholded at the top *τ* fraction, dilated by *h* graph hops to preserve the connectivity of the flagged region, and mapped into \[*w*<sub>min</sub>, *w*<sub>max</sub>\]; the projected view bias is then combined elementwise by maximum. The dilation step is not incidental. Localizing and then dilating to preserve spatial connectivity is the same principle applied independently in the medical-imaging literature , and it prevents a defect region from being fragmented into disconnected high-weight islands.

### Stage 5, Refinement

Refinement descends the combined energy of Equation <a href="#eq:combined-energy" data-reference-type="ref" data-reference="eq:combined-energy">[eq:combined-energy]</a>, scaled per vertex by the grounded weights as in Equation <a href="#eq:weighted-update" data-reference-type="ref" data-reference="eq:weighted-update">[eq:weighted-update]</a>. Vertices with low weight, meaning clean geometry, receive negligible updates; vertices with high weight receive the full step.

Three optimizers compose. The anchored Laplacian optimizer provides smoothing with a fidelity anchor, using cotangent weights and a hard per-step displacement clamp. The image-guided optimizer adds a differentiable silhouette loss against the photograph’s foreground mask, plus a CLIP similarity term. The diffusion prior optimizer applies score distillation from a frozen Stable Diffusion teacher , supplying a general “looks like a real object” signal rather than a photograph-specific one.

The distinction between the last two is worth stating, because they are complementary rather than redundant. The image-guided optimizer pulls the mesh toward this particular photograph, while the diffusion prior pulls it toward the manifold of plausible objects in general.

### Stage 6, Scoring and the Geometry-Preservation Guard

Each iteration is scored by
*S* = (1 − *ω*) *S*<sub>*l**o**o**p*</sub> + *ω* *s̄*<sub>*v**i**e**w*</sub> + *γ* *P*<sub>*f**i**d**e**l**i**t**y*</sub>,
where *S*<sub>*l**o**o**p*</sub> blends component count, genus, spectral irregularity and face quality; *s̄*<sub>*v**i**e**w*</sub> is the mean detected severity; and *P*<sub>*f**i**d**e**l**i**t**y*</sub> penalizes deviation of surface area from the original.

The guard is the safety property of the framework, and it exists because of a perverse incentive in Equation <a href="#eq:combined-score" data-reference-type="ref" data-reference="eq:combined-score">[eq:combined-score]</a>. Since fewer components and lower genus reduce *S*<sub>*l**o**o**p*</sub>, an unguarded search would select the most destroyed iteration, and a mesh of a flower would converge toward a mesh of a stick. The guard therefore imposes three rules.

1.  Symmetric disqualification. An iteration losing more than *α*<sub>*l**o**s**s*</sub> of the original surface area is rejected as destructive; one gaining more than *α*<sub>*g**r**o**w**t**h*</sub> is rejected as crumpled. A one-sided check would admit high-frequency noise, which inflates area while visibly destroying the surface.

2.  Baseline seeding. The candidate search is initialized with the unedited mesh, so an edit is retained only if it beats doing nothing.

3.  Rollback with backoff. A rejected edit returns to the last accepted state rather than compounding onto the damage, and the guidance step size is halved before the retry.

The guard is re-baselined after the repair stage, because repair legitimately removes area, which is its purpose, and charging that removal against the optimizer would block every subsequent edit.

## Technologies Identified

Table <a href="#tab:technologies" data-reference-type="ref" data-reference="tab:technologies">4.3</a> lists the technologies employed and the role of each. It differs from the corresponding table in the project proposal in three respects, all traceable to Table <a href="#tab:constraints" data-reference-type="ref" data-reference="tab:constraints">1.2</a>. The generation backbone is feed-forward rather than SDS-based, the differentiable renderer is pure PyTorch rather than a compiled rasterizer, and the multimodal detector is a quantized CPU build.

<div id="tab:technologies">

| **Category**             | **Technology**                  | **Role**                                                                   |
|:-------------------------|:--------------------------------|:---------------------------------------------------------------------------|
| 3D geometry              | Trimesh                         | Mesh input/output, topology extraction, vertex normals, surface sampling   |
| Rendering                | NumPy software rasterizer       | Multi-view buffers without GPU or display server                           |
| Differentiable rendering | Pure PyTorch soft rasterizer    | Gradient path from image loss to vertex positions                          |
| Spectral analysis        | SciPy sparse                    | Laplacian construction, partial eigensolvers, *k*-d tree nearest neighbors |
| Graph machine learning   | PyTorch Geometric               | Graph convolutional critic                                                 |
| Volumetric repair        | SciPy `ndimage`, marching cubes | Occupancy closing, flood fill, surface re-extraction                       |
| Image guidance           | CLIP                            | Photo-conditioned similarity and gradient                                  |
| Diffusion prior          | Stable Diffusion 1.5            | Frozen score-distillation teacher                                          |
| Multimodal detection     | LLaVA-v1.6 , 4-bit, CPU         | Optional per-view semantic inspection                                      |
| Generation               | Shap-E ; commercial API         | Producing the meshes that AGD corrects                                     |
| Application              | FastAPI, React                  | Interactive demonstration with live progress streaming                     |

Technologies employed in the AGD framework

</div>

## Features of the Technological Extension

The first feature is geometry-complete detection. The discriminator and critic operate on the mesh’s adjacency structure, detecting hallucinations invisible in any rendered view, including occluded components, interior shells and non-manifold patches. This property is absent from all image-based approaches, and Section <a href="#sec:eval-vlm" data-reference-type="ref" data-reference="sec:eval-vlm">7.8</a> demonstrates empirically why it is necessary rather than merely desirable.

The second feature is vertex-level spatial localization. The grounding module produces a weight map at vertex resolution, in contrast to the global scalar or text string produced by prior detection methods.

The third feature is topological correction capability. The repair stage edits the simplicial complex, and can therefore remove handles, delete floaters and close surfaces, a capability no vertex-motion optimizer and no image-space loss possesses.

The fourth feature is guarded, non-regressive operation. The guard guarantees that the framework never returns a mesh worse than its input under the evaluation criterion. If no edit improves on doing nothing, the original is returned unchanged.

The fifth feature is generator independence. AGD requires only a mesh. It therefore applies to open local generators and closed commercial services alike, and to assets whose provenance is unknown.

The sixth feature is quantitative audit. Every run emits a machine-readable report of topological and spectral properties before and after, making the framework usable as an inspection tool independently of its corrective function.

## Target Users and Use Scenarios

The first group is 3D content practitioners, game developers, visualization and e-commerce asset producers, who obtain meshes from generative services and need them to be simulation-ready, cleanly simplifiable or manufacturable. For this group the audit output is as valuable as the correction, because it identifies which assets require manual attention.

The second group is researchers in generative 3D who require an objective, reproducible measure of geometric quality for comparing generators. The cross-generator survey of Section <a href="#sec:eval-generator-survey" data-reference-type="ref" data-reference="sec:eval-generator-survey">7.7</a> is an instance of this use.

The third group is operators of generation pipelines, who can use the framework’s quality gate to reject and regenerate poor samples automatically, rather than passing defective geometry downstream.

## How the Process Addresses the Technological Gap

Table <a href="#tab:gap-mapping" data-reference-type="ref" data-reference="tab:gap-mapping">4.4</a> maps each component of the research gap stated in Section <a href="#sec:research-gap" data-reference-type="ref" data-reference="sec:research-gap">2.8</a> onto the stage of the workflow that addresses it.

<div id="tab:gap-mapping">

| **Gap component**                         | **Addressed by** | **Mechanism**                                                                                       |
|:------------------------------------------|:-----------------|:----------------------------------------------------------------------------------------------------|
| No geometric energy term in the objective | Stages 4, 6      | Composite discriminator defines an energy on topological and spectral properties of the mesh itself |
| No spatially localized correction signal  | Stage 4          | Per-vertex critic scores plus visibility-tested projection of view severities                       |
| Language channel of insufficient capacity | Stages 3, 4      | Detector output consumed numerically; no text is ever re-transmitted to a generative model          |
| Topology unreachable by vertex motion     | Stage 1          | Volumetric re-extraction edits the simplicial complex directly                                      |
| Mitigation requires generator access      | Whole pipeline   | Operates on a finished mesh, with no access to the generator                                        |

Mapping from research-gap components to workflow stages

</div>

The mechanism at the center of this mapping, the projection of a per-view severity onto only those vertices a camera can actually see, is illustrated in Figure <a href="#fig:fig_4_2_grounding" data-reference-type="ref" data-reference="fig:fig_4_2_grounding">4.2</a>.

<figure><img src="figures/fig_4_2_grounding.png" id="fig:fig_4_2_grounding" style="width:92.0%" alt="Projective grounding, mapping a per-view severity onto the vertices that view can actually see." /><figcaption aria-hidden="true">Projective grounding, mapping a per-view severity onto the vertices that view can actually see.</figcaption></figure>

## Summary

This chapter presented the conceptual design of Adversarial Geometric Distillation. It stated the hypothesis in two separately testable clauses, namely the effectiveness of spatial over semantic mediation, and applicability without generator access, and traced each to its inspiration in the literature. It specified the inputs and outputs, noting in particular that no text prompt appears anywhere in the framework, the conditioning signal being a photograph where one is available. It described the six-stage workflow, comprising structural repair before geometric refinement, multi-view rendering, independent and individually toggleable detectors, projective grounding with a visibility test, composed refinement optimizers, and a symmetric preservation guard with rollback and step-size backoff. It identified the technologies employed and the deviations from the proposal that hardware forced, enumerated six features of the extension, and identified its intended users. Finally it mapped each component of the research gap onto the stage that addresses it. Chapter <a href="#ch:design" data-reference-type="ref" data-reference="ch:design">5</a> now converts this conceptual blueprint into a system architecture.

# Analysis and Design

## Introduction

Chapter <a href="#ch:approach" data-reference-type="ref" data-reference="ch:approach">4</a> presented the conceptual design of Adversarial Geometric Distillation as a six-stage correction loop. This chapter converts that blueprint into a system architecture.

It sets out the architectural drivers and the rationale for each significant decision, presents the top-level layered architecture, decomposes the system into modules and describes the responsibility of each, specifies the data flow and the interfaces across which modules interact, describes the process and deployment architecture that the hardware constraints imposed, and locates the extended contribution precisely within the resulting structure. In accordance with the separation of concerns required of this chapter, algorithms, pseudocode and implementation detail are deferred to Chapter <a href="#ch:implementation" data-reference-type="ref" data-reference="ch:implementation">6</a>.

## Architectural Drivers

Software architecture is determined by the constraints that cannot be negotiated. Four such constraints shaped this system, and nearly every decision in the remainder of this chapter descends from one of them.

1.  Topology is unreachable by vertex motion (Section <a href="#sec:topology-unreachable" data-reference-type="ref" data-reference="sec:topology-unreachable">3.5.4</a>). A correction architecture that consists solely of an optimizer is incapable of addressing the dominant defect class, so the consequence is a structurally distinct repair stage, sequenced before refinement.

2.  Render-based detection is interior-blind. A shell buried inside the visible surface casts no silhouette; a tunnel through the interior alters shading only subtly, so the consequence is that the primary detection signal must be geometric, with view-based detectors contributory rather than authoritative.

3.  The correction objective rewards destruction. Because fewer components and lower genus improve the score, an unconstrained search converges toward deletion, so the consequence is that a preservation guard is a required architectural component, not an optional safeguard.

4.  Four gigabytes of video memory, and no compiled graphics toolchain, together force software rasterization, a pure-PyTorch differentiable renderer, quantized CPU inference for the multimodal detector, and serialized access to the accelerator.

## Rationale for the Design of the Extension

Table <a href="#tab:design-rationale" data-reference-type="ref" data-reference="tab:design-rationale">5.1</a> records each significant architectural decision, the driver that forced it, and the consequence of the alternative. Presenting the rejected alternative alongside the decision is deliberate. An architecture is justified by what it rules out as much as by what it adopts.

<div id="tab:design-rationale">

| **Decision**                                           | **Driver**           | **Consequence of the alternative**                                                                                              |
|:-------------------------------------------------------|:---------------------|:--------------------------------------------------------------------------------------------------------------------------------|
| Separate repair stage, sequenced before refinement     | Driver 1             | Refinement alone cannot alter *χ*; an earlier iteration of this system produced scores that never moved for exactly this reason |
| Critic consumes geometry only, never images            | Driver 2             | A view-conditioned critic inherits the blindness of the view; interior defects would be undetectable in principle               |
| Volumetric re-extraction as a repair sub-stage         | Drivers 1, 2         | No other mechanism in the framework can remove an interior shell                                                                |
| Preservation guard with baseline seeding               | Driver 3             | The best-iterate search selects the most destroyed candidate                                                                    |
| Guard re-baselined after repair                        | Driver 3             | Repair’s legitimate area removal is charged against the optimizer, blocking every subsequent edit                               |
| Detection as independent, toggleable detectors         | Ablation requirement | Ablation becomes a code change rather than a configuration change, and conditions cannot be isolated                            |
| Image-reference detector excluded from per-view fusion | Locality             | A whole-image similarity has no per-vertex meaning; fusing it dilutes genuine spatial signal                                    |
| Software rasterizer in pure NumPy                      | Driver 4             | Evaluation cannot run while the accelerator is occupied by generation                                                           |
| Differentiable renderer in pure PyTorch                | Driver 4             | Compiled differentiable rasterizers require a toolchain unavailable on the target machine                                       |
| Serialized accelerator access                          | Driver 4             | Two concurrent generations exceed available memory and neither completes                                                        |
| Correction layer independent of the web application    | Reusability          | The same loop could not be driven by the evaluation harness and the command-line interface                                      |

Architectural decisions, their drivers, and the rejected alternatives

</div>

## Top-Level Architecture

The system is organized into five layers, shown in Figure <a href="#fig:fig_5_1_architecture" data-reference-type="ref" data-reference="fig:fig_5_1_architecture">5.1</a>. Each layer depends only on those below it.

<figure><img src="figures/fig_5_1_architecture.png" id="fig:fig_5_1_architecture" style="width:92.0%" alt="Top-level layered architecture of the AGD system." /><figcaption aria-hidden="true">Top-level layered architecture of the AGD system.</figcaption></figure>

### Presentation Layer

A browser-based interface through which a user supplies a photograph, selects a generator and correction parameters, observes the pipeline executing in real time, and inspects the original and corrected meshes side by side together with the quantitative audit. Its role in the architecture is demonstrative. It makes the correction process observable, which matters for a system whose principal claim is that defects are invisible to ordinary inspection.

### Orchestration Layer

Accepts requests, manages job lifecycle and state, streams progress events to the presentation layer, serializes access to the accelerator, and applies the generation quality gate. This layer contains no correction logic.

### Generation Layer

Produces the mesh that the correction layer will audit. Two generator families are supported, a local feed-forward model executed as an isolated subprocess, and an online commercial service accessed over HTTP. The architectural significance of supporting both is that it demonstrates the generator-independence claim of Section <a href="#sec:novel-approach" data-reference-type="ref" data-reference="sec:novel-approach">1.5</a>. The correction layer receives a mesh and is indifferent to its provenance.

### Correction Layer

The research contribution. It realizes the six-stage loop of Section <a href="#sec:workflow" data-reference-type="ref" data-reference="sec:workflow">4.5</a> and is deliberately independent of every layer above it, communicating progress through an optional callback whose failures are absorbed, so that an unresponsive listener cannot disturb correction. This independence is what allows the identical loop to be driven by the web application, the command-line interface, the ablation harness and the ground-truth benchmark, a property that Chapter <a href="#ch:evaluation" data-reference-type="ref" data-reference="ch:evaluation">7</a> depends upon, because it guarantees that the evaluated system and the deployed system are the same system.

### Analysis Layer

Computes mesh-level quality scores and geometric error metrics, and hosts the experimental harnesses. It is separated from the correction layer so that the measures used to evaluate the system are not the measures the system optimizes, which is the architectural expression of the circularity concern addressed in Section <a href="#sec:eval-strategy" data-reference-type="ref" data-reference="sec:eval-strategy">7.2</a>.

## Module Decomposition

Within the correction and analysis layers, responsibility is divided as shown in Table <a href="#tab:modules" data-reference-type="ref" data-reference="tab:modules">5.2</a>. The decomposition follows the principle that judging and editing are distinct concerns, and that the several kinds of judgement are themselves distinct.

<div id="tab:modules">

| **Module**              | **Concern**                  | **Responsibility**                                                                            |
|:------------------------|:-----------------------------|:----------------------------------------------------------------------------------------------|
| Repair                  | Structural editing           | Rewrites the simplicial complex via volumetric re-extraction, floater removal, hole filling   |
| Renderer                | Observation                  | Produces multi-view RGB, depth, normal, silhouette and edge buffers without an accelerator    |
| Detectors               | Appearance judgement         | Independent per-view severity signals, combined by maximum fusion                             |
| Critic                  | Geometric judgement (local)  | Per-vertex anomaly score from mesh properties alone                                           |
| Discriminator           | Geometric judgement (global) | Mesh-level composite score from topological, spectral and face-quality terms                  |
| Grounding               | Fusion                       | Combines critic scores with visibility-projected view severities into a per-vertex weight map |
| Optimizers              | Geometric editing            | Vertex-position updates under the weighted energy                                             |
| Guard                   | Arbitration                  | Accepts, rejects or rolls back each iteration                                                 |
| Differentiable renderer | Gradient transport           | Supplies the image-to-vertex gradient path for image-guided optimizers                        |
| Geometry metrics        | Measurement                  | Distance, normal and perceptual error metrics for evaluation only                             |

Module responsibilities within the correction and analysis layers

</div>

### The Critic and the Discriminator Are Distinct

The distinction between these two modules is easily missed and is architecturally important.

The critic is per-vertex. Its output is a vector over \|*V*\| vertices, and its purpose is to determine where to edit. It feeds grounding.

The discriminator is per-mesh. Its output is a scalar, and its purpose is to determine whether a mesh is acceptable. It feeds the quality gate and the reporting layer.

Merging them would be a design error. A scalar cannot localize, and a per-vertex field is not a decision. Their separation is what allows the quality gate to operate on generation output before the correction layer is invoked at all.

### Two Renderers, Deliberately

The architecture contains two distinct renderers, and the duplication is intentional. The software rasterizer is fast and runs anywhere, but is not differentiable; it serves detection and reporting, where thousands of views may be produced but no gradient is required. The differentiable renderer is slow and memory-bounded, but transports gradients from an image loss to vertex positions; it serves image-guided refinement alone. Neither can perform the other’s function, and unifying them would force every detection render to pay the cost of differentiability.

## Data Flow and Interaction Design

Figure <a href="#fig:fig_5_2_dataflow" data-reference-type="ref" data-reference="fig:fig_5_2_dataflow">5.2</a> shows the end-to-end flow of data through the system for a single correction job.

<figure><img src="figures/fig_5_2_dataflow.png" id="fig:fig_5_2_dataflow" style="width:92.0%" alt="End-to-end data flow for a single correction job." /><figcaption aria-hidden="true">End-to-end data flow for a single correction job.</figcaption></figure>

### The Generation Quality Gate

Between generation and correction the orchestrator applies a gate whose rationale is a boundary condition of the entire research. The correction layer can clean up a mesh, but it cannot rescue one. Vertex smoothing cannot change topology, and even volumetric re-extraction only rebuilds the shape that is actually present. If a sample emerged as a blob bearing no resemblance to the photograph, no correction makes it resemble the photograph.

The gate therefore scores each generated sample and, if it falls below a threshold, discards it and regenerates with a different random seed rather than passing it downstream. Re-rolling is both cheaper and far more likely to help than refining unusable input.

This mechanism was arrived at independently, but it is the same conclusion reached by Hallo3D , whose detection module declines to apply its correction term when the input cannot be parsed, on the stated grounds that doing so would further degrade images already of poor quality. Two systems with different architectures converging on “do not attempt correction on input too degraded to correct” suggests a property of the paradigm rather than of either implementation.

The gate is applied only to local generators. An online service exposes no random seed to re-roll, and each call consumes account credit.

### Interfaces and Extension Points

Three interfaces carry the extensibility of the system, and every live path depends on these rather than on concrete implementations. The first is a detector interface, taking views and camera metadata in and producing per-view severities out. The second is an optimizer interface, which resets once per mesh and then steps with the current weights, optionally supporting step-size scaling so the guard can request a gentler retry. The third is a critic interface, taking a mesh in and producing a per-vertex score vector out.

Table <a href="#tab:extension-points" data-reference-type="ref" data-reference="tab:extension-points">5.3</a> records what a future extension must supply, and what remains unaffected. The value of this design is demonstrated by the ablation of Section <a href="#sec:eval-ablation" data-reference-type="ref" data-reference="sec:eval-ablation">7.6</a>, in which each experimental condition differs only in configuration.

<div id="tab:extension-points">

| **To add**   | **Supply**                | **Unaffected because**                            |
|:-------------|:--------------------------|:--------------------------------------------------|
| A detector   | The detector interface    | Fusion is a maximum over a list                   |
| An optimizer | The optimizer interface   | The loop invokes only reset and step              |
| A critic     | A per-vertex score vector | Grounding consumes an array, not a class          |
| A generator  | A generation adapter      | The correction layer never observes the generator |

Extension points and their isolation properties

</div>

## Process and Deployment Architecture

The 4 GB memory constraint has an architectural expression beyond algorithm choice, shown in Figure <a href="#fig:fig_5_3_process" data-reference-type="ref" data-reference="fig:fig_5_3_process">5.3</a>.

The application server, the correction layer, the evaluation harnesses and the image-guidance components share one runtime environment. Local generation executes in a separate environment, invoked as an isolated subprocess and serialized behind an exclusive lock. Three properties follow.

The first is memory isolation. Generation and correction never hold their peak allocations simultaneously. The second is fault isolation. A generator failure, whether an out-of-memory condition or a driver fault, surfaces as a subprocess exit code rather than terminating the server. The third is queueing rather than contention, because two concurrent generations would each require roughly two-thirds of available video memory and would page against one another until neither completed, jobs wait rather than compete. Online generation bypasses the lock entirely, since it consumes no local accelerator.

<figure><img src="figures/fig_5_3_process.png" id="fig:fig_5_3_process" style="width:92.0%" alt="Process and deployment architecture, showing environment separation and serialized accelerator access." /><figcaption aria-hidden="true">Process and deployment architecture, showing environment separation and serialized accelerator access.</figcaption></figure>

## Positioning the Extended Contribution

It is important to state precisely which parts of this architecture constitute the contribution of this research, and which are supporting infrastructure.

The supporting infrastructure, not claimed as novel, comprises the generators, the diffusion and image-text models used as guidance, the mesh library, the graph convolution operator, the marching-cubes algorithm, the web application, and the software rasterizer.

The extended contribution consists of four architectural elements.

1.  The grounding module, the fusion point at which a per-vertex geometric judgement and visibility-tested per-view evidence are combined into a single spatial correction signal. This is the element that replaces the semantic bottleneck of the closest prior work, and it is the architectural realization of the hypothesis.

2.  The sequencing of structural repair before geometric refinement, together with volumetric re-extraction as a repair sub-stage. This is what gives the framework the capability, absent from every method reviewed in Chapter <a href="#ch:literature" data-reference-type="ref" data-reference="ch:literature">2</a>, to alter topological invariants.

3.  The geometry-preservation guard, with symmetric disqualification, baseline seeding, rollback with step-size backoff, and re-baselining after repair. This converts a correction loop that could degrade its input into one that provably cannot, and it is the property that makes unattended operation defensible.

4.  The separation of per-vertex critic from per-mesh discriminator, which permits localization and admission control to be distinct decisions and makes the quality gate possible.

A useful test of this positioning is that removing any of the four leaves a system that still runs but no longer answers the research question. Removing the grounding module leaves an unlocalized repair tool; removing repair leaves a smoother that cannot address the dominant defect class; removing the guard leaves a loop whose optimum is destruction; removing the critic/discriminator separation leaves a system that cannot decline to act.

## Summary

This chapter converted the conceptual design of Chapter <a href="#ch:approach" data-reference-type="ref" data-reference="ch:approach">4</a> into a system architecture. It identified four architectural drivers, namely the unreachability of topology by vertex motion, the interior-blindness of render-based detection, the destructive incentive in the correction objective, and the hardware ceiling, and recorded each significant design decision against the driver that forced it and the alternative it displaced. It presented a five-layer architecture in which the correction layer is deliberately independent of the application above it, guaranteeing that the evaluated system and the deployed system are identical. It decomposed the correction and analysis layers into modules, drawing particular attention to two separations that are easy to overlook, namely per-vertex critic from per-mesh discriminator, and differentiable from non-differentiable renderer. It specified the data flow, the generation quality gate and its independent corroboration in the literature, and the three interfaces that carry extensibility. Finally it stated precisely which architectural elements constitute the contribution of this research. Chapter <a href="#ch:implementation" data-reference-type="ref" data-reference="ch:implementation">6</a> now describes how this architecture was realized.

# Implementation

## Introduction

Chapter <a href="#ch:design" data-reference-type="ref" data-reference="ch:design">5</a> specified the architecture of the AGD system. This chapter describes how that architecture was realized, covering the development environment, the hardware and software platforms, the implementation of each module, the central algorithms in pseudocode, the integration of the components into a working pipeline, and the testing carried out during development.

Where the implementation departs from the design, or from what the project proposal anticipated, the departure is stated together with the constraint that forced it. Two implementation defects discovered during development are also documented, because both had consequences for measurement and both are instructive.

## Overall Development Environment

Development was carried out in Python 3.10 on Windows 11, using Git for version control. The codebase is organized into a correction package containing the loop, repair, detectors, optimizers and differentiable renderer; a set of supporting modules for the critic, discriminator, grounding, rendering, guidance and metrics; a server package hosting the web application; a browser client; and a scripts directory containing generation adapters and evaluation harnesses.

### Two Isolated Runtime Environments

The deployment architecture of Section <a href="#sec:deployment" data-reference-type="ref" data-reference="sec:deployment">5.7</a> is realized as two separate Python virtual environments. The primary environment hosts the application server, the correction loop, the evaluation harnesses, and the accelerated components used for image guidance. A second, generation-only environment hosts the local feed-forward generator and is invoked as a subprocess.

This separation is not stylistic. It was adopted after an incident in which a package installed into the system interpreter rather than the project environment caused the image-guidance components to fail silently. The pipeline continued to run and produced output, but the guidance contribution was absent. A strict rule that no interpreter other than the project environments is ever invoked was adopted in response, and is recorded here because silent degradation is the most dangerous class of environment fault in a research codebase.

## Hardware and Software Platforms

All work was performed on the hardware of Table <a href="#tab:hardware" data-reference-type="ref" data-reference="tab:hardware">1.1</a>, an RTX 2050 with 4 GB of video memory, an eight-core AVX2 processor without AVX-512 support, and 16 GB of system memory. Table <a href="#tab:impl-adaptations" data-reference-type="ref" data-reference="tab:impl-adaptations">6.1</a> records the implementation adaptations this forced, each of which differs from what the proposal specified.

<div id="tab:impl-adaptations">

| **Proposal specified**                                             | **Implemented**                                               | **Reason**                                                                                       |
|:-------------------------------------------------------------------|:--------------------------------------------------------------|:-------------------------------------------------------------------------------------------------|
| SDS text-to-3D generation via a framework requiring ≥<!-- -->12 GB | Feed-forward image-to-3D generation plus a commercial service | The required framework cannot be loaded in 4 GB; the target hallucination mechanism is unchanged |
| Full-precision multimodal model on a 24 GB accelerator             | 7B-parameter model, 4-bit quantized, executed on the CPU      | Same model family at a feasible footprint                                                        |
| Compiled differentiable rasterizer                                 | Pure-PyTorch soft rasterizer                                  | No C++/CUDA toolchain available                                                                  |
| Accelerated multi-view rendering                                   | Pure-NumPy software rasterizer                                | Rendering must proceed while the accelerator is occupied                                         |
| Latest inference runtime                                           | Runtime pinned to an earlier release                          | Later builds are compiled for AVX-512 and terminate immediately on this processor                |

Implementation adaptations forced by the available hardware

</div>

## Module-wise Implementation

### Mesh Ingestion and the Vertex-Welding Requirement

Meshes are loaded through the geometry library, centered, and scaled into a unit bounding box so that all distance metrics are comparable across objects.

A defect discovered during evaluation is documented here because it materially affected measurement. The library’s standard loading call does not merge vertices that were split along texture-coordinate seams. A textured mesh is therefore presented to the pipeline with duplicated vertices at every seam, and its connectivity is read incorrectly. On the commercial-service outputs the effect was severe. The pipeline observed an average of 160 connected components where the true value was 2, and a floater mass of 96% where the true value was approximately 0%. Table <a href="#tab:uvseam" data-reference-type="ref" data-reference="tab:uvseam">6.2</a> gives representative cases.

<div id="tab:uvseam">

| **Mesh** | **Components as loaded** | **True components** |
|:---------|:------------------------:|:-------------------:|
| Sample A |           256            |          5          |
| Sample B |           233            |          1          |
| Sample C |            43            |          1          |

Effect of unmerged texture-seam vertices on observed connectivity

</div>

The defect is invisible on untextured output, which is why it survived until textured meshes were first evaluated. The correction is a position-welding load path applied uniformly at every ingestion point. The methodological lesson is general and worth stating plainly. Topological metrics are only meaningful on position-welded meshes, and reporting connectivity on seam-split input is a silent and severe error rather than a noisy one.

### Discriminator

The discriminator computes the mesh-level composite score. Topological invariants are obtained from the Euler characteristic (Equation <a href="#eq:euler" data-reference-type="ref" data-reference="eq:euler">[eq:euler]</a>) and connected components via a sparse graph traversal. Spectral quantities use the trace identities of Equation <a href="#eq:traces" data-reference-type="ref" data-reference="eq:traces">[eq:traces]</a> for eigenvalue variance, avoiding eigendecomposition entirely, and a sparse partial eigensolver for the Fiedler value. Face-quality terms cover per-face aspect ratio, degenerate-face fraction and non-manifold edge count. The four penalties are combined with the weights of Table <a href="#tab:penalties" data-reference-type="ref" data-reference="tab:penalties">3.2</a>.

### Critic

Both critic variants consume the same four per-vertex features, so that the learned variant’s contribution is isolated to how it combines them rather than to what it observes, namely degree anomaly as a valence *z*-score, edge-length anomaly as a *z*-score of mean incident edge length, curvature anomaly as the deviation of the vertex normal from the mean neighbor normal, and a floater score approaching unity for vertices on small components, computed with a sparse connected-components routine that remains fast on meshes of several hundred thousand vertices.

The heuristic critic combines these through the fixed linear blend of Equation <a href="#eq:critic-score" data-reference-type="ref" data-reference="eq:critic-score">[eq:critic-score]</a>, with weights 0.15, 0.15, 0.35 and 0.35 respectively. Curvature and component membership are weighted highest because they correspond most directly to the two most common defect classes.

The learned critic passes the same features through two graph convolutional layers with a hidden width of 16 and a rectified linear activation, followed by a logistic output. Message passing means a vertex’s score depends on its neighbors’ raw signals, which yields spatially coherent localization, so that an entire hallucinated region scores together rather than producing independent per-vertex verdicts.

#### Training the Learned Critic, and Its Ceiling

Training is the point at which an honest limitation must be recorded. There exists no corpus of meshes annotated with per-vertex ground-truth hallucination labels, and constructing one by hand was beyond the scope of this project. The learned critic is therefore trained by regression against the heuristic critic’s continuous output under a mean-squared-error loss, with validation held out per mesh rather than per vertex, so that a mesh’s own geometry cannot leak between training and validation partitions.

The training corpus was constructed from ModelNet10 , which ships only clean models. Each clean mesh was paired with corrupted copies carrying one of three injected defects, namely a displaced spike, a deleted face patch, or an appended disconnected blob, so that the critic observes both clean and defective geometry.

The resulting model reproduces the heuristic with a validation Pearson correlation of approximately 0.94 and a mean squared error of 9.3 × 10<sup> − 4</sup>. Two consequences follow, and both are stated plainly rather than deferred to the limitations section.

First, the learned critic is bounded above by the heuristic it distils from. It can approximate that function and localize more coherently, but it cannot be more accurate than its supervision. Second, the reported correlation measures agreement with the heuristic, not accuracy against ground truth, and must not be read as the latter. The synthetic corruptions used for the ground-truth benchmark do carry known per-vertex provenance and would supply genuine labels; retraining against them is identified as further work in Section <a href="#sec:further-work" data-reference-type="ref" data-reference="sec:further-work">8.6</a>.

### Multi-View Renderer

The renderer is a software rasterizer written entirely in NumPy, requiring neither an accelerator nor a display server. Camera positions follow Equation <a href="#eq:fibonacci" data-reference-type="ref" data-reference="eq:fibonacci">[eq:fibonacci]</a>. Each camera emits five buffers, namely Phong-shaded RGB with ambient, diffuse and Blinn-Phong specular terms; perspective-correct depth by 1/*z* interpolation; a per-pixel barycentrically interpolated normal map; a binary silhouette; and an edge map from depth-gradient thresholding.

A configuration detail carries measurement consequences. Face colors may be hashed for appearance-consistency checks, or rendered as uniform neutral grey. Whenever a vision-language model or image-text encoder inspects the renders, uniform shading is used, because hashed per-face color is an artificial signal that such models were never trained to interpret.

### Detectors

Each detector implements the interface of Section <a href="#sec:interfaces" data-reference-type="ref" data-reference="sec:interfaces">5.6.2</a> and emits per-view severities. Consistency detection embeds views and computes angularly weighted all-pairs disagreement, preferring depth embeddings because they are invariant to shading. Janus detection compares near-opposite view pairs after horizontal mirroring. Depth-anomaly detection measures internal depth-tear density and silhouette fragmentation. Image-reference detection embeds the conditioning photograph and near-frontal renders with an image-text encoder and additionally computes silhouette intersection over union.

Detector results are combined by maximum fusion. The image-reference detector’s result is deliberately routed around the fusion step and surfaced separately, because a whole-image similarity carries no per-vertex locality; including it would raise the severity of every view uniformly and dilute genuine spatial signal.

### Topology Repair and Volumetric Re-extraction

Repair runs three sub-stages in sequence. Volumetric re-extraction voxelizes the surface onto a padded grid at a resolution of 160, applies a morphological closing whose radius must exceed half the widest hole to be bridged, flood-fills the exterior to obtain a solid, optionally carves that solid with the photograph’s foreground mask, applies light Gaussian smoothing to suppress voxel stepping, and re-extracts the outer surface by marching cubes . Floater removal discards components below a face-count fraction, always retaining the largest. Hole filling closes boundary loops and is disabled by default.

Because re-extraction rewrites rather than edits, the result is validated before acceptance. A mesh whose surface area falls outside the ratio range \[0.4, 2.5\] relative to its input is rejected as a failed re-extraction, and the pipeline falls back to surface-local repair. The rejection case is not a failure mode but a designed one. Section <a href="#sec:eval-gt" data-reference-type="ref" data-reference="sec:eval-gt">7.5</a> shows it engaging on 3 of 10 benchmark meshes and preventing a distorted result in each case.

### Optimizers

Three optimizers compose behind the common interface.

The anchored Laplacian optimizer performs four inner steps per outer iteration at a learning rate of 0.10 with decay 0.9, balancing the smoothing and anchor terms of Equation <a href="#eq:combined-energy" data-reference-type="ref" data-reference="eq:combined-energy">[eq:combined-energy]</a>. It uses cotangent weights and clamps each vertex’s per-step displacement to a small fraction of the bounding-box diagonal. An adaptive schedule shifts the balance from smoothing toward fidelity across the run, so that early iterations denoise and later iterations preserve.

The image-guided optimizer combines an image-text similarity term with a differentiable silhouette loss. The silhouette term proved to be the component that actually alters shape. It renders the mesh’s soft alpha from the photograph’s viewpoint and descends the squared difference against the photograph’s foreground mask, auto-aligned by centroid and area-radius so that it measures shape rather than framing. Section <a href="#sec:eval-silhouette" data-reference-type="ref" data-reference="sec:eval-silhouette">7.9</a> reports the controlled experiment establishing that the image-text term alone produces no measurable shape change.

The diffusion-prior optimizer applies score distillation from a frozen Stable Diffusion teacher . One scope reduction is recorded. Image-conditioned teachers such as Zero-1-to-3 require a network with additional pose and image conditioning channels for which no pipeline was available in the installed library version, so a fixed generic text prompt is used instead. This makes the term a general plausibility prior rather than a photograph-specific one, which is precisely the role assigned to it in Section <a href="#sec:workflow" data-reference-type="ref" data-reference="sec:workflow">4.5</a>.

#### Conditioning the Displacement Rather Than the Gradient

One implementation detail materially determined whether image-guided refinement worked at all, and it is not obvious.

Adaptive per-coordinate optimizers normalize each coordinate independently, so early steps are approximately a fixed magnitude multiplied by the sign of the gradient. Every coordinate therefore moves the same distance in whatever direction a noisy render gradient happened to point. Two consequences follow. The surface crumples into high-frequency noise, and any conditioning applied to the gradient beforehand is destroyed by the normalization.

The solution adopted is to condition the resulting displacement instead. Graph diffusion over the one-ring neighborhood preserves the low-frequency, regional component of the update, namely the part capable of representing a real shape correction, while per-vertex jitter cancels. The displacement is then projected onto the vertex normal, because tangential motion cannot alter the silhouette, which is the only quantity the image losses observe, and can only slide vertices across the surface and degrade the triangulation.

### Differentiable Renderer

Because no compiled differentiable rasterizer could be installed, one was written in pure PyTorch. Two design decisions follow from the constraint. Soft coverage assigns each pixel a differentiable membership in each triangle via a sigmoid of the signed distance to the nearest edge, so that silhouette and occlusion gradients exist at all. A hard depth buffer is non-differentiable at precisely the boundaries that matter. Pixel chunking bounds peak memory. The pixel-by-face interaction tensor is the memory bottleneck, so pixels are processed in blocks and peak allocation depends on the block size rather than the image resolution, allowing the renderer to fit in the memory remaining after the diffusion teacher is resident.

### The Geometry-Preservation Guard

The guard is implemented as an arbitration step at the end of each iteration.

Two area references are established. The growth reference is the raw surface area of the input. The loss reference is the area of a lightly smoothed copy of the input, that is, the area with the mesh’s own high-frequency roughness removed. The distinction matters, because raw area over-counts by however much noise a mesh carries, so denoising alone would register as destruction against a raw reference and every legitimate edit would be rejected.

An iteration is disqualified if it loses more than 12% of the loss reference or gains more than 15% of the growth reference. A dead-band of 2% applies to the soft fidelity penalty only, never to the hard disqualification thresholds. The candidate search is seeded with the unedited mesh so that an edit is retained only if it improves on doing nothing, and the guard is re-baselined after the repair stage so that repair’s legitimate area removal is not charged against the optimizer.

On rejection the mesh reverts to the last accepted state and the guidance optimizers’ step size is halved. The backoff is monotone, never increased mid-run, so that a working step size, once found, is retained. Before this mechanism existed, a twelve-iteration run inflated surface area from 31% to 71% above the input and terminated early at iteration 2.

### Generation Quality Gate

The gate scores each generated sample with the discriminator and re-rolls the generator with a different seed if the score exceeds a threshold of 0.45, up to three attempts, retaining the least-bad sample if none passes. The threshold was calibrated on a synthetic damage series. A box with 12% of its faces removed plus added floaters scores 0.38 and is kept, because the repair stage handles that level of damage; one with 25% removed scores 0.49 and is re-rolled. The gate is disabled for the online generator, which exposes no seed and bills per call.

### Web Application

The application server exposes endpoints for job submission, progress streaming, job status and mesh retrieval. Progress is delivered as a server-sent event stream to which the correction loop contributes through the callback described in Section <a href="#sec:toplevel" data-reference-type="ref" data-reference="sec:toplevel">5.4</a>; exceptions raised by a listener are absorbed, so an unresponsive client cannot disturb correction. The browser client renders both meshes for side-by-side inspection and plots the topology and score trajectories across iterations. Figure <a href="#fig:fig_6_1_application" data-reference-type="ref" data-reference="fig:fig_6_1_application">[fig:fig_6_1_application]</a> shows the interface during a correction run.

> **\[FIGURE TO BE INSERTED: The interactive web application during a correction run, showing live stage progress and the before/after comparison.\]**  
> *Generation prompt:* A clean web application screenshot mock-up in light theme, 16:9. Left sidebar, an upload panel with a thumbnail of an input photograph, a generator dropdown, and numeric fields for views and iterations. Main area split into two 3D viewport panels side by side, labeled “Original” and “Corrected”, each showing a grey shaded 3D mesh of the same object, the left one with a small floating fragment beside it and a visible tunnel, the right one clean. Below the viewports, a horizontal stage-progress strip with six pills, namely Repair, Render, Detect, Ground, Refine, Guard, with the first four filled/complete, the fifth active, the sixth pending. Right panel, a metrics table showing Components 3 -&gt; 1, Genus 4 -&gt; 0, Watertight No -&gt; Yes, Loop score 0.398 -&gt; 0.067, and a small line chart of score versus iteration trending downward. Modern flat interface design, neutral greys and one accent color.  
> `figures/`

## Algorithms and Pseudocode

### The Correction Loop

Algorithm <a href="#alg:loop" data-reference-type="ref" data-reference="alg:loop">[alg:loop]</a> gives the six-stage loop. Note that the input is a mesh and an optional photograph; there is no text prompt anywhere in the procedure.

```
ALGORITHM 6.1  Guarded six-stage correction loop

INPUT :  mesh M0, optional photograph P, configuration C
OUTPUT:  corrected mesh M*, audit report R

  M        <- M0
  A_growth <- area(M0)
  A_loss   <- area(smooth(M0))          # roughness-free loss reference
  best     <- score(M0)                 # seed with "do nothing"
  M_best   <- M0 ;  M_good <- M0 ;  s <- 1.0

  for k = 0 .. C.outer_iters - 1 do
      # -- Stage 1: structural repair (k = 0 only, by default) -------------
      if k = 0 and C.repair then
          M_r <- repair(M, C)           # voxel re-extraction, floaters, holes
          if accepted(M_r) then
              M <- M_r
              A_growth <- area(M) ;  A_loss <- area(smooth(M))   # re-baseline
          end if
      end if

      # -- Stage 2: render -------------------------------------------------
      V <- render_views(M, C.num_views) # RGB, depth, silhouette, normal, edge

      # -- Stage 3: detect --------------------------------------------------
      sev <- max_fuse( [d.detect(V) for d in detectors] )

      # -- Stage 4: ground --------------------------------------------------
      bias <- project_to_visible_vertices(M, sev)   # depth-buffer test
      w    <- region_weights( critic.score(M), bias, C )

      # -- Stage 5: refine ---------------------------------------------------
      M_new <- optimizer.step(M, w, k)

      # -- Stage 6: score and guard -----------------------------------------
      loss   <- 1 - area(M_new) / A_loss
      growth <- area(M_new) / A_growth - 1
      if loss > C.max_loss or growth > C.max_growth then
          M <- M_good                   # roll back, do not compound damage
          s <- s / 2 ;  optimizer.scale_steps(s)
          continue
      end if
      M <- M_new ;  M_good <- M_new
      S <- combined_score(M, mean(sev), loss, growth)
      if S < best then  best <- S ;  M_best <- M  end if
      if converged(best) then break end if
  end for

  return M_best, audit(M0, M_best)
```

Two properties of Algorithm <a href="#alg:loop" data-reference-type="ref" data-reference="alg:loop">[alg:loop]</a> deserve emphasis. Seeding `best` with the score of the unedited mesh means an edit is kept only if it strictly improves on inaction. Rolling back to `M_good` rather than continuing from the rejected state means damage cannot accumulate across iterations.

### Volumetric Re-extraction

Algorithm <a href="#alg:voxel" data-reference-type="ref" data-reference="alg:voxel">[alg:voxel]</a> gives the repair sub-stage that removes interior shells.

```
ALGORITHM 6.2  Volumetric re-extraction

INPUT :  mesh M, resolution r, closing radius c, optional mask K
OUTPUT:  single watertight mesh M', or NONE if validation fails

  O     <- voxelize_surface(M, resolution = r)     # occupancy grid
  O     <- pad(O, c + 2)
  Oc    <- binary_closing(O, radius = c)           # bridge holes < 2c wide
  S     <- flood_fill_exterior(Oc)                 # exterior -> complement
  Solid <- NOT S                                   # interior shells absorbed
  if K is not NONE then
      Solid <- carve_by_silhouette(Solid, K)       # visual-hull carve
  end if
  Solid <- gaussian_smooth(Solid, sigma)           # suppress voxel stepping
  M'    <- marching_cubes(Solid)
  M'    <- largest_component(M')
  M'    <- rescale_to_frame_of(M)
  if area(M') / area(M) not in [0.4, 2.5] then
      return NONE                                  # failed re-extraction
  end if
  return M'
```

The flood-fill step is the operative one for interior shells. Filling from the exterior and complementing marks every voxel not reachable from outside as solid, so any buried surface is absorbed into the interior and simply ceases to exist when the outer surface is re-extracted. No view-based method can achieve this, because the shell is never observed.

### Grounding

Algorithm <a href="#alg:ground" data-reference-type="ref" data-reference="alg:ground">[alg:ground]</a> gives the fusion of geometric and view evidence.

```
ALGORITHM 6.3  Projective grounding to per-vertex weights

INPUT :  mesh M, per-view severities sev, camera angles A,
         critic scores z, fraction tau, hops h, range [w_min, w_max]
OUTPUT:  per-vertex weight vector w

  bias <- zeros(|V|)
  for each view v in sev do
      D        <- depth_buffer(M, A[v])            # rasterize once
      visible  <- vertices of M whose projected depth == D at their pixel
      for i in visible do
          bias[i] <- max(bias[i], sev[v])          # accumulate by maximum
      end for
  end for

  t    <- quantile(z, 1 - tau)                     # top tau fraction
  mask <- dilate_over_graph(z >= t, hops = h)      # preserve connectivity
  w    <- full(|V|, w_min)
  w[mask] <- w_min + normalize(z[mask]) * (w_max - w_min)
  w    <- max(w, w_min + bias * (w_max - w_min))   # elementwise fusion
  return w
```

The visibility test is what distinguishes this from the directional heuristic used in earlier iterations of this work. Selecting vertices whose normals face the camera assigns severity to geometry hidden behind the surface; rasterizing a depth buffer and comparing projected depth restricts the assignment to vertices the camera can actually see.

## Workflow Diagram

Figure <a href="#fig:fig_6_2_workflow" data-reference-type="ref" data-reference="fig:fig_6_2_workflow">6.1</a> shows the implemented pipeline end to end, including the two runtime environments and the points at which each module is invoked.

<figure><img src="figures/fig_6_2_workflow.png" id="fig:fig_6_2_workflow" style="width:92.0%" alt="Implemented pipeline workflow, from photograph to audited corrected mesh." /><figcaption aria-hidden="true">Implemented pipeline workflow, from photograph to audited corrected mesh.</figcaption></figure>

## Integration of Components

Integration follows the interface contracts of Section <a href="#sec:interfaces" data-reference-type="ref" data-reference="sec:interfaces">5.6.2</a>. The correction loop is constructed with a critic, a list of detectors and an optimizer, all injected by the caller. Four callers exist, namely the web application, the command-line interface, the ablation harness and the ground-truth benchmark, and all four drive the same loop.

This uniformity is not incidental; it is a methodological requirement. An earlier version of the ablation harness invoked a single-pass refinement function that the system no longer used, and consequently reported a score change of exactly zero on every row, because it was measuring code that was no longer part of the pipeline. Routing every experiment through the production entry point is what guarantees that the evaluated system and the deployed system are the same system, and the episode is recorded in Section <a href="#sec:problems-encountered" data-reference-type="ref" data-reference="sec:problems-encountered">8.5</a> as one of the more instructive failures of the project.

## Testing During Development

Testing during development consisted of a smoke script exercising the discriminator, the renderer and the geometry-metric modules on a reference mesh, supplemented by manual inspection of rendered output and by the evaluation harnesses themselves.

This is reported precisely rather than favorably. The smoke script does not contain assertions. It computes and prints values, and reports success unconditionally, so it can fail only by raising an exception. It also does not exercise the correction loop, the repair module, the guard, the critic or the grounding module, that is, none of the components that constitute the contribution of this research. Its practical value during development was confined to detecting import errors, interface breakage and outright crashes.

Verification of the components that matter was therefore carried out through the evaluation harnesses of Chapter <a href="#ch:evaluation" data-reference-type="ref" data-reference="ch:evaluation">7</a> and through manual inspection, rather than through automated regression tests. This is a genuine weakness of the engineering process. Its consequence is that a silent numerical regression in the correction path would not have been detected automatically, and the two defects documented in Sections <a href="#sec:impl-ingestion" data-reference-type="ref" data-reference="sec:impl-ingestion">6.4.1</a> and <a href="#sec:problems-encountered" data-reference-type="ref" data-reference="sec:problems-encountered">8.5</a> were both found by manual measurement rather than by a test. Constructing a proper test suite covering the loop, repair, guard, critic and grounding modules is identified as the highest-priority engineering work in Section <a href="#sec:further-work" data-reference-type="ref" data-reference="sec:further-work">8.6</a>.

## Summary

This chapter described the realization of the AGD architecture. It recorded the two-environment runtime structure and the silent-failure incident that motivated it, and set out the implementation adaptations forced by 4 GB of video memory and the absence of a compiled graphics toolchain. It described each module in turn, namely the ingestion path and the texture-seam welding defect that made every textured mesh’s connectivity wrong until corrected; the discriminator’s trace-identity shortcut that avoids eigendecomposition; the four-feature critic, its graph convolutional variant, and the honest statement that regression against a heuristic bounds the learned critic above by that heuristic, the software and differentiable renderers and why both are required, volumetric re-extraction with its area-ratio validation, the three composed optimizers and the displacement conditioning without which image-guided refinement crumples the surface, and the guard with its dual area references, symmetric thresholds, baseline seeding, re-baselining and monotone backoff. It gave pseudocode for the correction loop, volumetric re-extraction and projective grounding, and described the integration discipline that ensures every experiment drives the production pipeline. Finally it reported the state of automated testing accurately, including what the existing smoke script does not verify. Chapter <a href="#ch:evaluation" data-reference-type="ref" data-reference="ch:evaluation">7</a> now evaluates the implemented system.

# Evaluation

## Introduction

This chapter evaluates whether the objectives stated in Section <a href="#sec:objectives" data-reference-type="ref" data-reference="sec:objectives">1.2</a> were achieved, and whether the hypothesis of Chapter <a href="#ch:approach" data-reference-type="ref" data-reference="ch:approach">4</a> is supported by measurement.

It begins with the evaluation strategy, which is shaped by two methodological traps specific to this problem. It then describes the experimental setup, the datasets and the metrics, and reports five experiments, namely a ground-truth recovery benchmark on controlled corruptions, a component-wise ablation on real generator output, a cross-generator defect survey, an assessment of view-based multimodal detection, and a controlled validation of image-grounded geometric correction. A qualitative case study follows, and the chapter closes with an explicit account of the threats to validity.

Every number reported in this chapter is reproducible by the commands listed in Appendix A.

## Evaluation Strategy

### Two Traps This Design Avoids

Evaluating a correction system of this kind admits two failure modes that would render the results meaningless, and the design is organized around avoiding both.

The first trap is circularity. The correction loop optimizes an internal hallucination score. Reporting that this score decreased after refinement therefore proves nothing whatsoever; it demonstrates only that an optimizer optimized. The response is that the loop’s own score is never used as headline evidence. The primary result is distance to an independent ground-truth mesh that the loop never observes.

The second trap is that distance to the input is not distance to the truth. The obvious geometric metric, namely Chamfer distance between the output and the mesh that was fed in, is exactly backwards for a repair stage. A successful repair legitimately moves the mesh away from a corrupted input, and would be penalized for doing so. This trap is particularly acute for volumetric re-extraction, which produces entirely new vertices by construction. The response is that the headline metric is distance to the true mesh; where no truth exists, only topological outcomes are reported, and distance-to-input columns are explicitly excluded from interpretation.

### Experimental Design

Five experiments follow from this reasoning, summarized in Table <a href="#tab:experiments" data-reference-type="ref" data-reference="tab:experiments">7.1</a>.

<div id="tab:experiments">

| **Expt** | **Question**                                                                                      | **Design**                                                    | **Ground truth?**    |
|:---------|:--------------------------------------------------------------------------------------------------|:--------------------------------------------------------------|:---------------------|
| A        | Given a known shape damaged by known defects, how much of the true shape does correction recover? | Controlled corruption of watertight solids; distance to truth | Yes                  |
| B        | On real generator output, what does each pipeline component contribute?                           | Cumulative component ablation; topology only                  | No                   |
| C        | Does improving visual quality remove geometric defects?                                           | Survey of raw output across three generators                  | No                   |
| D        | Can view-based multimodal detection localize these defects?                                       | Detector run on meshes of known condition                     | Yes (mesh condition) |
| E        | Does image guidance actually correct geometry?                                                    | Controlled single-case target-shape test                      | Yes (target shape)   |

Structure of the evaluation

</div>

Experiment A is the quantitative headline. It is non-circular, ground-truthed and significance-tested. Experiment B shows the same components behaving on genuine generator output. Experiments C, D and E establish premises on which the architecture depends, and two of them return negative results that are reported in full.

### Participants

No human participants were involved in this evaluation. All results are computational measurements on meshes. The absence of a human study is a limitation, stated as such in Section <a href="#sec:threats" data-reference-type="ref" data-reference="sec:threats">7.11</a>.

## Experimental Setup and Datasets

All experiments were run on the hardware of Table <a href="#tab:hardware" data-reference-type="ref" data-reference="tab:hardware">1.1</a>. Neither Experiment A nor Experiment B requires an accelerator.

### Ground-Truth Corpus

Ground-truth meshes are drawn from ModelNet10 . Raw ModelNet models are open, non-manifold computer-aided-design shells, that is, a chair is a set of thin panels, not a solid, whereas the generation pipeline under study produces closed volumetric blobs. Comparing the two directly would measure the representational mismatch rather than the correction. Each object is therefore first solidified into a single watertight target at a grid resolution of 192, higher than the resolution used by the correction under test so that the target remains the finer reference.

Objects that do not admit a clean watertight solidification, such as those with thin legs or fine gaps, are excluded rather than scored unfairly. This restricts the benchmark to chunky furniture classes, which is a scope limit stated here rather than concealed.

#### Choice of Dataset

The project proposal anticipated evaluation on Objaverse and Google Scanned Objects . ModelNet10 was substituted, for a reason that is methodological rather than convenient. The benchmark requires a watertight ground truth, and ModelNet’s simple closed-form geometry solidifies cleanly, whereas scanned and artist-authored corpora are predominantly open, thin-shelled and resistant to clean solidification, precisely the class this benchmark already has to exclude. The substitution is recorded as a deviation in Section <a href="#sec:threats" data-reference-type="ref" data-reference="sec:threats">7.11</a>, together with the specific validity cost it incurs.

### The Corruption Model

Each ground-truth solid is corrupted with the three characteristic failure modes of the generators under study. The first is floaters, namely small disconnected blobs scattered around the object. The second is holes, a random 6% of faces deleted, opening the surface. The third is an interior shell, a copy scaled to 0.45 and buried inside the object, invisible from every external viewpoint.

The interior shell is included deliberately, because it is the defect to which every view-based method, including the one proposed in the closest prior work, is structurally blind.

### Real-Mesh Corpus

Experiment B uses real meshes produced by this project’s own pipeline from photographs, of roughly 80,000 to 110,000 faces each. No ground truth exists for these, so only topological outcomes are interpretable.

Experiment C surveys 80 raw generator outputs already on disk, namely 66 from the local feed-forward generator, 8 from a commercial online service, and 6 from a second local generator. No new generation calls were made, and no credits were consumed.

## Performance Metrics

All distances are reported in normalized units, fractions of the bounding-box diagonal, every mesh having been scaled into a unit box, so that values are comparable across objects. Lower is better except where marked. Table <a href="#tab:metrics" data-reference-type="ref" data-reference="tab:metrics">7.2</a> lists each metric together with the defect characteristic it is most sensitive to, which is what makes the pattern of results in Section <a href="#sec:eval-gt" data-reference-type="ref" data-reference="sec:eval-gt">7.5</a> interpretable.

<div id="tab:metrics">

| **Metric**                | **Direction** | **Sensitive to**                                                  |
|:--------------------------|:--------------|:------------------------------------------------------------------|
| Chamfer distance          | ↓             | Average surface accuracy; dominated by bulk shape                 |
| 95th-percentile Hausdorff | ↓             | Worst-case surface error; dominated by floaters and buried shells |
| Normal consistency        | ↑             | Orientation agreement at matched points                           |
| Mean angular error        | ↓             | Orientation error in degrees                                      |
| Connected components      | ↓             | Fragmentation (*β*<sub>0</sub>)                                   |
| Absolute genus            | ↓             | Spurious handles and tunnels                                      |
| Watertightness            | ↑             | Whether the surface bounds a solid                                |

Metrics used, and what each is sensitive to

</div>

The topological metrics are method-agnostic. Unlike the distance metrics, they carry no dependence on how the ground truth was constructed. For this reason they are treated as the robust headline, a decision whose justification appears in Section <a href="#sec:threats" data-reference-type="ref" data-reference="sec:threats">7.11</a>.

Significance across meshes is assessed by the paired Wilcoxon signed-rank test , reported with the rank-biserial correlation as an effect size. A paired non-parametric test is appropriate because the same meshes are compared under different conditions and the per-mesh error distributions are not assumed normal.

## Experiment A, Ground-Truth Recovery

### Design

Each corrupted mesh is repaired two ways and each result scored against the ground-truth solid. The first way is repair (surface), namely floater removal and boundary-loop hole filling only, i.e. the surface-local repair that existed before this work. The second way is repair (voxel), namely volumetric re-extraction as contributed by this work, at grid resolution 160.

The contrast between these two conditions, on identical corrupted input, isolates the contribution of volumetric re-extraction.

### Results

*N* = 10 meshes were scored, of 18 candidates; 8 were excluded for not solidifying cleanly at grid 192. Classes represented are sofa, bed, dresser, monitor, bathtub. Table <a href="#tab:gt-results" data-reference-type="ref" data-reference="tab:gt-results">7.3</a> reports errors to the ground-truth solid.

<div id="tab:gt-results">

| **Metric**                          | **Corrupted** | **Repair (surface)** | **Repair (voxel)** |
|:------------------------------------|:-------------:|:--------------------:|:------------------:|
| Chamfer ↓                           |    0.0414     |        0.0305        |     **0.0257**     |
| HD95 ↓                              |    0.0805     |        0.0659        |     **0.0370**     |
| Normal consistency ↑                |     0.776     |        0.812         |     **0.886**      |
| Mean angular error (<sup>∘</sup>) ↓ |     22.60     |        19.77         |     **14.30**      |
| Components ↓                        |      8.0      |         2.0          |      **1.3**       |
| \|genus\| ↓                         |     6148      |         116          |       **40**       |
| Watertight ↑                        |     0/10      |         0/10         |      **7/10**      |

Experiment A, error to ground truth, *N* = 10 meshes, normalized units

</div>

### Significance

Paired Wilcoxon signed-rank tests on Chamfer distance to ground truth give two results. Voxel repair versus corrupted input shows a median improvement of +34.0%, *W* = 0.0, **p** **=** **0.0020**, rank-biserial correlation  =  + 1.00, significant with maximal effect size, since every mesh improved. Voxel versus surface repair shows a median  + 1.6%, *W* = 18.0, *p* = 0.375, not significant on Chamfer distance.

### Interpretation

The second result is reported as prominently as the first because it is informative rather than disappointing. On raw surface accuracy the two repair strategies are statistically indistinguishable, since both pull the mesh toward the truth, and neither is decisively better at reproducing bulk shape.

The advantage of volumetric re-extraction lies elsewhere, on precisely the metrics that correspond to the hallucination defects themselves. HD95 falls by 44% relative to surface repair (0.037 versus 0.066), and the worst-case surface error, which is driven by floaters and the buried interior shell, is roughly halved. Absolute genus falls to 40 from 116, and 7 of 10 meshes become watertight where surface repair produced none, so only volumetric re-extraction yields closed, correct-topology output.

The contribution of this work is therefore topological correctness rather than a marginal gain in surface accuracy, which is exactly what the method does by construction, and exactly what Section <a href="#sec:topology-unreachable" data-reference-type="ref" data-reference="sec:topology-unreachable">3.5.4</a> predicts no vertex-motion optimizer could achieve.

Figure <a href="#fig:fig_7_1_gt_metrics" data-reference-type="ref" data-reference="fig:fig_7_1_gt_metrics">7.1</a> presents the error metrics graphically, and Figure <a href="#fig:fig_7_2_gt_watertight" data-reference-type="ref" data-reference="fig:fig_7_2_gt_watertight">7.2</a> the topological outcomes. The contrast between the two makes the point directly, since the error bars narrow modestly, while the watertight count moves from zero to seven.

<figure><img src="figures/fig_7_1_gt_metrics.png" id="fig:fig_7_1_gt_metrics" style="width:92.0%" alt="Experiment A, error to ground truth across the three conditions." /><figcaption aria-hidden="true">Experiment A, error to ground truth across the three conditions.</figcaption></figure>

<figure><img src="figures/fig_7_2_gt_watertight.png" id="fig:fig_7_2_gt_watertight" style="width:92.0%" alt="Experiment A, watertight rate and topological outcomes by condition." /><figcaption aria-hidden="true">Experiment A, watertight rate and topological outcomes by condition.</figcaption></figure>

### Graceful Degradation, an Unplanned Finding

On 3 of the 10 meshes the voxel and surface results are near-identical. Inspection of the per-mesh results shows why. In each of those cases the area-ratio validation inside the repair stage (Section <a href="#sec:impl-repair" data-reference-type="ref" data-reference="sec:impl-repair">6.4.6</a>) rejected the volumetric re-extraction, because thin features were lost at grid 160, the area ratio fell outside the accepted band, and the pipeline correctly fell back to surface repair rather than returning a distorted mesh.

The method therefore either succeeds (7 of 10, all watertight) or self-rejects and does no harm (3 of 10). It did not regress a single mesh below the surface-repair baseline. This was not a designed experiment, but rather the guard doing its job, and it is direct evidence for the safety property claimed in Section <a href="#sec:stage-guard" data-reference-type="ref" data-reference="sec:stage-guard">4.5.6</a>, and it is arguably the most defensible result in this chapter.

## Experiment B, Component-Wise Ablation on Real Output

### Design

Inputs are 8 real meshes produced by this pipeline from photographs. No ground truth exists, so this experiment reports topology only. The conditions, listed in Table <a href="#tab:ablation-conditions" data-reference-type="ref" data-reference="tab:ablation-conditions">7.4</a>, are cumulative, so each row isolates the marginal contribution of one component.

<div id="tab:ablation-conditions">

| **Condition**            | **Critic** | **Repair**     | **Refinement**               |
|:-------------------------|:-----------|:---------------|:-----------------------------|
| Baseline                 | —          | —              | None (input scored only)     |
| Heuristic                | Heuristic  | Surface        | Anchored Laplacian (uniform) |
| Cotangent                | Heuristic  | Surface        | \+ cotangent weighting       |
| Learned critic           | Learned    | Surface        | \+ cotangent                 |
| **Learned + volumetric** | Learned    | **Volumetric** | \+ cotangent                 |

Experiment B, ablation conditions

</div>

The contrast between the last two rows isolates the contribution of this work: volumetric repair together with the guard re-baselining that permits refinement to retain its edits.

### Results

Table <a href="#tab:ablation-results" data-reference-type="ref" data-reference="tab:ablation-results">7.5</a> reports the topological outcome of each condition.

<div id="tab:ablation-results">

| **Condition**            | **Components (mean)** | **Watertight** | **Score changed** |
|:-------------------------|:---------------------:|:--------------:|:-----------------:|
| Baseline (input)         |          2.1          |      0/8       |         —         |
| Heuristic                |          2.1          |      8/8       |        0/8        |
| Cotangent                |          2.1          |      8/8       |        0/8        |
| Learned critic           |          2.1          |      8/8       |        0/8        |
| **Learned + volumetric** |        **1.4**        |      8/8       |      **6/8**      |

Experiment B, topological outcomes on 8 real meshes

</div>

### Interpretation

These results must be read carefully, and the honest reading is less flattering than the table alone suggests.

The meshes in this corpus are already near-clean, with 1 to 2 components and genus 0 to 4, because the generator performs its own interior cleanup at extraction time. There is consequently little for the loop to fix, and the aggregate score is essentially flat for every condition except the last. The only condition that changes topology at all is the volumetric one, which merges the object and its base into a single watertight component on 5 of the 8 meshes.

On the 2 meshes that were already a single clean component, forcing volumetric re-extraction added a small handle, raising genus by one, the same thin-feature effect observed in Experiment A, and the reason volumetric repair is gated rather than applied unconditionally.

Two further caveats are recorded for reproducibility. First, the aggregate score barely moves because it derives from the mesh-level composite score, which is stubborn on near-clean input; the topology columns are the honest signal and are consistent with Experiment A. Second, one mesh triggered a pathological optimizer slowdown under the cotangent condition, with a single-condition wall-clock time in the hours. This is a performance defect in the inner loop on certain meshes rather than a result, and it is the reason per-condition timings are not reported here. Its diagnosis is given in Section <a href="#sec:problems-encountered" data-reference-type="ref" data-reference="sec:problems-encountered">8.5</a>.

The methodological lesson is that this corpus was the wrong instrument for this question. A defect-stratified corpus, splitting meshes into defective and clean by a stated rule and reporting each separately, would isolate the components far more sharply, and is identified as further work in Section <a href="#sec:further-work" data-reference-type="ref" data-reference="sec:further-work">8.6</a>.

### Baseline Conditions

Objective 4 of Section <a href="#sec:objectives" data-reference-type="ref" data-reference="sec:objectives">1.2</a> promises comparison against baseline conditions, and precision about what was and was not run is required here.

Baselines that were run. Experiment A compares against two, namely the corrupted input itself, which is the null condition of doing nothing, and surface-local repair, which is the pre-existing method this work extends. Experiment B’s baseline row is the unmodified input, and its cumulative structure makes each earlier row a baseline for the row beneath it.

Baselines that were not run. No published external method was reproduced as executable code. Two specific comparisons are absent and would strengthen the claim materially. The first is unweighted Laplacian smoothing with no critic weighting and no repair, the naive floor that answers “what would happen with none of this framework’s contributions”. The second, and more important, is marching-cubes re-extraction alone, without the morphological closing, the silhouette carve or the area-ratio validation. Without that second condition, the headline result of Experiment A is equally consistent with the explanation “voxelization beats surface repair”, which would credit nothing to this work specifically. This is the most significant evidentiary gap in the present evaluation, it is stated as such, and it is the first item of further work in Section <a href="#sec:further-work" data-reference-type="ref" data-reference="sec:further-work">8.6</a>.

Reproducing the closest prior work was not attempted, for a reason that is structural rather than practical. It acts inside the generation loop and requires an accelerator configuration unavailable here, and its correction term cannot alter the topological quantities that constitute this evaluation’s headline. A comparison would not be meaningful on these metrics.

## Experiment C, Cross-Generator Defect Survey

### Motivation

This experiment tests a premise on which the entire research rests. If commercial generators have solved geometric hallucination, then a correction layer addresses a problem that no longer exists.

### Results

Table <a href="#tab:generator-survey" data-reference-type="ref" data-reference="tab:generator-survey">7.6</a> reports 80 raw generator outputs, measured after the vertex-welding correction of Section <a href="#sec:impl-ingestion" data-reference-type="ref" data-reference="sec:impl-ingestion">6.4.1</a>.

<div id="tab:generator-survey">

|                       |       |                 |                       |                |                      |
|:----------------------|:-----:|:---------------:|:---------------------:|:--------------:|:--------------------:|
| **Generator**         | **N** | **Components**  |     **\|genus\|**     | **Watertight** | **\|genus\| &gt; 2** |
|                       |       | *mean / median* | *mean / median / max* |                |                      |
| Local feed-forward    |  66   |   5.14 / 2.0    |  9.46 / **6.2** / 93  |  65/66 (98%)   |     43/66 (65%)      |
| **Online commercial** |   8   |   2.00 / 1.5    |  8.12 / **7.0** / 16  | **5/8 (62%)**  |    **6/8 (75%)**     |
| Local single-image    |   6   |   4.83 / 3.0    |    2.08 / 1.2 / 6     |   5/6 (83%)    |      2/6 (33%)       |

Experiment C, geometric defects in raw output across three generators

</div>

### Interpretation

The commercial service has genuinely solved one defect class and not the other.

What it has solved is floating fragments. Mean floater mass is approximately 0%, against 12.5% for the local generator, and the mean component count falls from 5.14 to 2.00. These are the defects that are immediately visible in a rendered preview.

What it has not solved is spurious handles. Its median absolute genus is 7.0 against the local generator’s 6.2, and 75% of its meshes carry more than two spurious tunnels against 65%. It is also the least watertight of the three generators surveyed.

The accurate statement is therefore as follows.

> Commercial generators have largely solved the visible hallucination class, namely floating blobs and disconnected debris, and have not solved the invisible class, namely spurious handles, tunnels and non-watertight boundaries. Because the remaining defects are concealed beneath a high-quality texture, they are invisible to exactly the inspection method that most users apply, namely looking at the asset.

This experiment originated in a doubt rather than a hypothesis. Commercial output looked flawless, which raised the question of what remained to be corrected. That a trained observer inspected textured commercial output and judged it defect-free, when it carries a median of 7.0 spurious handles, is itself the finding. It is direct evidence that visual inspection is not a sufficient quality criterion for generated 3D geometry, which is the premise on which Section <a href="#sec:novel-approach" data-reference-type="ref" data-reference="sec:novel-approach">1.5</a> rests.

It also establishes the reach claim of the hypothesis. These defects occur in output from a closed service with no accessible optimization loop, no negative prompt and no exposed random seed, a class of generator that every mitigation method reviewed in Chapter <a href="#ch:literature" data-reference-type="ref" data-reference="ch:literature">2</a> structurally cannot address.

Limitation. *N* = 8 for the commercial service. The floater conclusion is robust, since 0% against 12.5% is not a marginal difference. The genus conclusion is stated as “the commercial service shows no advantage on genus in this sample” rather than as a claim that it is worse. Eight meshes do not support the stronger claim.

Figure <a href="#fig:fig_7_3_generator_survey" data-reference-type="ref" data-reference="fig:fig_7_3_generator_survey">7.3</a> presents the two defect classes side by side, and the divergence between the panels is the finding of this experiment.

<figure><img src="figures/fig_7_3_generator_survey.png" id="fig:fig_7_3_generator_survey" style="width:92.0%" alt="Experiment C, the visible defect class is solved; the invisible class is not." /><figcaption aria-hidden="true">Experiment C, the visible defect class is solved; the invisible class is not.</figcaption></figure>

## Experiment D, Assessment of View-Based Multimodal Detection

### Motivation and Design

The project proposal anticipated a multimodal detector contributing per-view severity signals, following the approach of the closest prior work . This experiment measures whether that detector, in the configuration the available hardware permits, actually discriminates.

The detector was run on rendered views of three meshes whose geometric condition was independently known, giving 18 view-mesh pairs.

### Results

Table <a href="#tab:vlm-results" data-reference-type="ref" data-reference="tab:vlm-results">7.7</a> reports the severity the detector assigned to each mesh alongside that mesh’s independently measured geometric condition.

<div id="tab:vlm-results">

| **Mesh**             | **True geometric condition**  | **Reported severity** |
|:---------------------|:------------------------------|:----------------------|
| Reference clean mesh | Clean                         | **0.100**             |
| Hallucinated mesh    | **15 components**, genus  − 5 | **0.100**             |
| Corrected mesh       | 2 components, genus 8         | **0.100**             |

Experiment D, multimodal detector severity against known mesh condition, 3 meshes × 6 views

</div>

The detector returned an identical severity of 0.100 on every one of the 18 pairs, the same value for a clean mesh and for a mesh fragmented into 15 disconnected pieces.

This was verified not to be a parsing-failure default. The implementation’s fallback values are 0.90, 0.55, 0.25 and 0.05, with 0.30 for parse-uncertain responses; none is 0.100. The model was returning well-formed structured output and answering 0.1 every time. Its free-text notes, moreover, restated the query’s own defect vocabulary in negated form, listing back the exact categories the prompt had enumerated.

### Interpretation

A detector with zero variance has zero discriminative power, whatever its apparent accuracy on any individual mesh. Expressed in the terms of the semantic 3D hallucination literature, this is the random-pair test of Peng *et al.*  already run, with a hallucination rate of 100%, since the model gives identical answers on different inputs, indicating that it is mapping the question to a fixed answer rather than integrating visual context.

Three causes are identifiable, and only the first is addressable by better prompting.

1.  Prompt design. Requesting a calibrated floating-point severity on an unfamiliar scale invites anchoring; the model has no grounded notion of what 0.1 versus 0.6 severity means. A binary protocol of the kind used by 3D-POPE would be a more appropriate instrument.

2.  Model capacity. The reference implementation uses a 34-billion-parameter model on a data-center accelerator. The configuration available here is 7 billion parameters at 4-bit quantization on a CPU, roughly a fifth of the parameters, further quantized, on the task’s hardest axis, fine-grained spatial reasoning.

3.  Domain gap. The renders are untextured neutral-grey shaded surfaces on a black background, while the model was pre-trained on natural photographs. Its notes describe the render medium rather than the geometry.

### The Deeper Reason, and Why It Justifies the Architecture

Beyond these three causes lies a structural one, and it is the most important finding in this section.

The defect class that dominates real generator output is the class that renders convey worst. Table <a href="#tab:render-signature" data-reference-type="ref" data-reference="tab:render-signature">7.8</a> sets this out against the prevalence measured in Experiment C.

<div id="tab:render-signature">

| **Defect**         | **Signature in a render**                                                 | **Measured prevalence**                               |
|:-------------------|:--------------------------------------------------------------------------|:------------------------------------------------------|
| Floating fragments | **Strong**, visibly detached blobs                                        | Local 12.5% floater mass; commercial ≈<!-- -->0%      |
| Spurious handles   | **Weak**, an interior tunnel alters no silhouette and only subtle shading | **Median \|genus\| 6.2 and 7.0, the dominant defect** |
| Interior shells    | **None**, a buried shell casts no silhouette                              | Present in raw local output                           |

Render signature of each defect class against its measured prevalence

</div>

The conclusion follows directly. No view-based detector, whether this one, a larger one, or a perfect one, can serve as the primary signal for the defect class that actually dominates, because that class is very nearly invisible in renders. This is an argument from the geometry of the problem rather than from the weakness of any particular model.

This is why the architecture of Chapter <a href="#ch:design" data-reference-type="ref" data-reference="ch:design">5</a> places a geometry-only critic on the critical path, excludes the image-reference detector from per-view fusion, leaves the multimodal detector disabled by default, and includes volumetric re-extraction as the only mechanism capable of reaching interior defects. Those decisions were taken on theoretical grounds in Section <a href="#sec:drivers" data-reference-type="ref" data-reference="sec:drivers">5.2</a>; this experiment converts them from reasoned to evidenced.

The result is reported here as a measured negative result rather than as a working component, because that is what it is. An examiner who runs the detector will observe the constant 0.100 regardless of what the text claims.

## Experiment E, Controlled Validation of Image-Grounded Correction

### Motivation

A limitation surfaced during development, namely that the loop’s image grounding was not actually correcting geometry. Two paths existed, an image-text detector that only raised a global correction weight, and an image-text optimizer that moved vertices toward the photograph’s embedding, but the latter is a global semantic signal with a very small similarity margin, so it barely altered shape. The stage that fixed geometry was image-blind, and the stage that used the image could not fix geometry.

A differentiable silhouette loss was added in response. This experiment validates it in isolation.

### Design and Results

A sphere mesh was optimized toward a target shape, a tall ellipse, under three correction settings, with front-view silhouette intersection over union against the target as the measure. This is a single controlled case, *N* = 1. Table <a href="#tab:silhouette" data-reference-type="ref" data-reference="tab:silhouette">7.9</a> reports the outcome.

<div id="tab:silhouette">

| **Correction**                | **IoU before** | **IoU after** |
|:------------------------------|:--------------:|:-------------:|
| Image-text similarity only    |     0.001      |     0.001     |
| **Silhouette loss** (*w* = 1) |     0.001      |   **0.723**   |
| Silhouette loss (*w* = 5)     |     0.001      |     0.689     |

Experiment E, silhouette intersection over union against the target shape, controlled single case

</div>

### Interpretation

Image-text similarity alone produces no shape change whatsoever; the silhouette loss reshapes the outline decisively. The higher weight overshoots, confirming that the term is doing real geometric work rather than merely regularizing.

Precision about what this establishes is warranted, since the win belongs to differentiable rasterization and a foreground mask, not to a vision-language model. Taken with Experiment D, the two results converge on the same conclusion, namely that across both the detection and the correction paths, the image-understanding components contributed no measurable geometric effect, while the geometric components did.

The scope of the silhouette loss is also bounded. It corrects shape and proportion, that is, the outer outline. It cannot create interior holes, because that is a topological change no vertex movement can make (Section <a href="#sec:topology-unreachable" data-reference-type="ref" data-reference="sec:topology-unreachable">3.5.4</a>); that case is addressed by the silhouette-carved volumetric repair. It is also single-view by necessity, since one photograph pins only the frontal outline.

## Qualitative Results

### A Case Where the Loop’s Own Score Diverges from Topology

The input photograph shows a sofa. The generator produced a mesh fragmented into eleven disconnected components carrying a combined genus of five, none of which corresponds to any feature a sofa should have; a correctly generated sofa is a single genus-0 solid. Table <a href="#tab:sofa-case" data-reference-type="ref" data-reference="tab:sofa-case">7.10</a> compares the surface-repair pipeline against the volumetric one.

<div id="tab:sofa-case">

|                     | **Surface repair** | **Volumetric repair** |
|:--------------------|:------------------:|:---------------------:|
| Loop score          |   0.623 → 0.262    |   0.623 → **0.212**   |
| Genus               |       5 → 15       |       5 → **0**       |
| Components          |       11 → 1       |        11 → 1         |
| Watertight          |        Yes         |          Yes          |
| Area ratio to input |        1.11        |         0.82          |
| Best iteration kept |         3          |           0           |

Qualitative case, correction of a fragmented, genus-5 generated sofa

</div>

Volumetric repair recovers the correct topology outright. Genus falls from 5 to 0 and the eleven fragments merge into a single solid, exactly the topology a real sofa should have, while the loop’s own score falls from 0.623 to 0.212.

Surface repair tells a more complicated story, and it is reported in full because the complication is instructive rather than an inconvenience to smooth over. Its loop score also falls, to 0.262, an improvement of comparable size to the volumetric condition. Its measured genus, however, rises from 5 to 15. Merging fragments without volumetric re-extraction pulls formerly separate pieces into contact without resolving them into a single consistent solid, and the refinement stage’s own vertex displacement can introduce further self-intersection as a side effect of denoising, neither of which the loop’s composite score penalizes as heavily as it rewards the drop in view severity and component count. This is precisely the circularity risk stated in Section <a href="#sec:eval-strategy" data-reference-type="ref" data-reference="sec:eval-strategy">7.2</a>, made concrete. The loop’s own score can improve alongside a topological defect it does not fully see, which is why the headline results of this chapter are reported against ground truth or against topology measured independently, never against this score alone.

### The Precondition Finding

An honest account of this case requires stating what it does not fully show.

The volumetric result recovers a recognizable sofa silhouette, with a distinct backrest and two seat-cushion divisions, closer to the photograph than the raw generated mesh was. It is not a faithful reproduction. Marching cubes re-extraction leaves a blocky, voxel-stepped surface far coarser than the smooth upholstery of the photograph, and no repair or refinement stage can add surface detail the generator never produced.

This is the honest limitation of the entire approach. Correction quality is upper-bounded by generation quality. It is not a defect of the refinement stage. It is the reason the generation quality gate of Section <a href="#sec:quality-gate" data-reference-type="ref" data-reference="sec:quality-gate">5.6.1</a> exists, since the cheapest route to a better final mesh is to re-roll a bad generation, not to refine it.

It is worth recording that the closest prior work reaches the same conclusion independently, stating that the quality of its results is inherently tied to the performance of the baseline generator . Two systems with different architectures arriving at the same precondition indicates a property of the generation-detection-correction paradigm rather than a shortcoming of either implementation.

Figure <a href="#fig:fig_7_4_eight_case" data-reference-type="ref" data-reference="fig:fig_7_4_eight_case">7.4</a> shows the input photograph alongside both corrected results, presented in full including the coarse, blocky surface finish of the volumetric result, because a case reported honestly, defects included, is worth more to the reader than a selected success.

<figure><img src="figures/fig_7_4_eight_case.png" id="fig:fig_7_4_eight_case" style="width:92.0%" alt="Qualitative case, a generated sofa corrected from genus 5, eleven components to genus 0, one component." /><figcaption aria-hidden="true">Qualitative case, a generated sofa corrected from genus 5, eleven components to genus 0, one component.</figcaption></figure>

## Threats to Validity

Table <a href="#tab:threats" data-reference-type="ref" data-reference="tab:threats">7.11</a> states each threat to the validity of this evaluation together with the mitigation adopted, or, where no mitigation was possible, an explicit acknowledgement. The three entries set in bold are those an examiner should weigh most heavily, because they bound what the results can be taken to show.

<div id="tab:threats">

| **Threat**                                                                    | **Mitigation, or acknowledgement**                                                                                                                                                                                                                                     |
|:------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| The loop optimizes its own score, so improvement is circular                  | The headline metric is distance to an independent ground truth the loop never observes (Experiment A)                                                                                                                                                                  |
| Distance to input rewards *not* changing the mesh                             | Ground-truth recovery uses distance to truth; the ablation reports topology only                                                                                                                                                                                       |
| **Ground-truth solidification shares a method family with volumetric repair** | Part of the voxel condition’s Chamfer advantage is therefore true by construction. This is why the headline is stated as topology, which is method-agnostic, and as the voxel-versus-surface contrast on identical input, rather than as raw Chamfer                   |
| Synthetic corruption is modeled on, not sampled from, real generator defects  | Experiment B and the qualitative case use genuine generator output                                                                                                                                                                                                     |
| Solidification restricts the corpus to chunky classes                         | Stated as a scope limit; thin-structure classes are out of scope for Experiment A                                                                                                                                                                                      |
| Small sample sizes (*N* = 10, *N* = 8)                                        | Paired non-parametric testing with effect sizes rather than means alone; the commercial-generator conclusion is deliberately weakened to “no advantage in this sample”                                                                                                 |
| **No external published baseline was reproduced**                             | Acknowledged in Section <a href="#sec:eval-baselines" data-reference-type="ref" data-reference="sec:eval-baselines">7.6.4</a>. The absent marching-cubes-only condition is the most significant evidentiary gap in this evaluation                                     |
| **Dataset substitution** from the proposed scanned corpora to ModelNet10      | Justified by the watertight-target requirement in Section <a href="#sec:eval-setup" data-reference-type="ref" data-reference="sec:eval-setup">7.3</a>; the cost is that the ground truth is simplified computer-aided-design geometry rather than real scanned objects |
| No human evaluation                                                           | Acknowledged limitation; the closest prior work conducts a 58-participant study, and no comparable study was performed here                                                                                                                                            |
| Learned critic validated against a heuristic, not against truth               | Stated explicitly in Section <a href="#sec:impl-critic" data-reference-type="ref" data-reference="sec:impl-critic">6.4.3</a>; the reported correlation measures agreement, not accuracy                                                                                |

Threats to validity and the mitigation adopted for each

</div>

## Summary

This chapter evaluated the AGD framework through five experiments designed around two methodological traps, namely the circularity of reporting a score the system optimizes, and the invalidity of distance-to-input as a quality measure for a repair stage.

Experiment A established the headline result on ground truth. Volumetric re-extraction improved Chamfer distance by a median of 34.0% over corrupted input (*p* = 0.0020, maximal effect size), reduced worst-case surface error by 44% relative to surface-local repair, and produced watertight correct-topology meshes on 7 of 10 cases where surface repair produced none. Crucially, it also showed that voxel and surface repair are statistically indistinguishable on raw surface accuracy, since the contribution is topological correctness, not marginal geometric gain. On the remaining 3 meshes the guard self-rejected and the pipeline did no harm, providing direct evidence for the safety property claimed in the design.

Experiment B isolated the contribution of volumetric repair on real generator output, while recording honestly that the corpus was near-clean and therefore a poor instrument for the question. Experiment C established the premise of the research by measurement. A commercial service has eliminated the visible defect class almost entirely while showing no advantage on the invisible one, with a median absolute genus of 7.0, confirming that visual inspection is not a sufficient quality criterion. Experiment D reported a measured negative result, namely that the multimodal detector returns a constant severity of 0.100 irrespective of mesh condition, and showed that this is not merely a capacity limitation but follows from the fact that the dominant defect class has almost no render signature, which independently justifies the geometry-first architecture. Experiment E confirmed that image-text similarity produces no geometric change while a differentiable silhouette loss does.

The chapter stated plainly which baseline conditions were run and which were not, identifying the absent marching-cubes-only condition as the most significant evidentiary gap, and set out the threats to validity in full. Chapter <a href="#ch:conclusion" data-reference-type="ref" data-reference="ch:conclusion">8</a> now assesses these results against the four objectives of Section <a href="#sec:objectives" data-reference-type="ref" data-reference="sec:objectives">1.2</a>.

# Conclusion and Further Work

## Introduction

This chapter concludes the thesis. It summarizes the achievements quantitatively, assesses the extent to which each of the four objectives stated in Section <a href="#sec:objectives" data-reference-type="ref" data-reference="sec:objectives">1.2</a> was met, discusses the limitations of the work, describes the substantive problems encountered during the research, and proposes further work.

## Summary of Achievements

This research designed, implemented and evaluated Adversarial Geometric Distillation, a post-generation correction layer that keeps the entire detect-and-correct cycle for geometric hallucination inside the geometric domain. Table <a href="#tab:achievements" data-reference-type="ref" data-reference="tab:achievements">8.1</a> summarizes the quantitative outcomes.

<div id="tab:achievements">

| **Achievement**                                 | **Measurement**                                                                             | **Evidence**                                                                                                              |
|:------------------------------------------------|:--------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------|
| Surface accuracy recovered from corrupted input | Median Chamfer improvement **34.0%**, *p* = 0.0020, rank-biserial  + 1.00                   | Section <a href="#sec:eval-gt" data-reference-type="ref" data-reference="sec:eval-gt">7.5</a>                             |
| Worst-case surface error reduced                | **HD95  − 44%** versus surface-local repair (0.037 vs 0.066)                                | Section <a href="#sec:eval-gt" data-reference-type="ref" data-reference="sec:eval-gt">7.5</a>                             |
| Topological correctness achieved                | **7 of 10** meshes watertight, versus **0 of 10** for surface repair                        | Section <a href="#sec:eval-gt" data-reference-type="ref" data-reference="sec:eval-gt">7.5</a>                             |
| Spurious handles reduced                        | Mean \|genus\| **6148 → 40** from corrupted input                                           | Section <a href="#sec:eval-gt" data-reference-type="ref" data-reference="sec:eval-gt">7.5</a>                             |
| Non-regression guaranteed in practice           | **0 of 10** meshes regressed below the baseline; guard self-rejected on 3                   | Section <a href="#sec:eval-gt" data-reference-type="ref" data-reference="sec:eval-gt">7.5</a>                             |
| Topology corrected on real generator output     | Components **2.1 → 1.4**; 5 of 8 merged to a single watertight component                    | Section <a href="#sec:eval-ablation" data-reference-type="ref" data-reference="sec:eval-ablation">7.6</a>                 |
| Full topology recovery demonstrated             | Generated sofa, genus **5 → 0**, eleven fragments merged into a single watertight component | Section <a href="#sec:eval-qualitative" data-reference-type="ref" data-reference="sec:eval-qualitative">7.10</a>          |
| Premise established by measurement              | **80** raw generations surveyed; commercial service median \|genus\| **7.0**                | Section <a href="#sec:eval-generator-survey" data-reference-type="ref" data-reference="sec:eval-generator-survey">7.7</a> |
| Image-grounded geometric correction validated   | Silhouette intersection over union **0.001 → 0.723**; image-text term **0.001 → 0.001**     | Section <a href="#sec:eval-silhouette" data-reference-type="ref" data-reference="sec:eval-silhouette">7.9</a>             |
| View-based detection assessed                   | Constant severity **0.100** across all **18** view-mesh pairs                               | Section <a href="#sec:eval-vlm" data-reference-type="ref" data-reference="sec:eval-vlm">7.8</a>                           |

Quantitative summary of achievements

</div>

Beyond the numbers, three findings of the research merit separate statement.

The dominant residual defect class is invisible. The survey of 80 generations established that improvements in visual quality do not remove geometric defects and actively conceal them. This reframes the contribution, since the value of a geometric audit layer lies precisely in reaching what inspection cannot.

The contribution is topological, not geometric. Volumetric re-extraction and surface-local repair are statistically indistinguishable on Chamfer distance; the decisive advantage lies in watertightness and genus. Reporting this distinction rather than obscuring it behind an aggregate score is itself a methodological result.

The image-understanding path did not work, and that justifies the architecture. Both the multimodal detector and the image-text optimizer were measured and found to produce no discriminative or geometric effect. Rather than weakening the thesis, this independently supports its central architectural decision, because the defect class that dominates has almost no render signature.

## Achievement of the Objectives

### Objective 1, Critical Review of the Literature

Achieved. Chapter <a href="#ch:literature" data-reference-type="ref" data-reference="ch:literature">2</a> reviewed the field chronologically and thematically, from point-set and voxel generation through neural fields, score-distilled optimization and feed-forward synthesis to mesh-native generation and multimodal correction. It contributed a distinction absent from the existing literature, namely between semantic and geometric 3D hallucination, which positions the several bodies of work that share the term and scopes this thesis precisely. It examined the closest prior work at the level of mechanism rather than in outline, producing a five-row comparison establishing that the limitation is architectural. The method acts inside the generation loop and corrects through an image-space loss incapable of altering topological invariants.

### Objective 2, Study of the Technology and Definition of the Gap

Achieved. Chapter <a href="#ch:technology" data-reference-type="ref" data-reference="ch:technology">3</a> examined score distillation, spectral graph theory, algebraic topology, graph convolution and self-distillation, justified the selection of each, positioned the extension within the artificial-intelligence body of knowledge, and stated the limitations of each foundation. It defined the research gap in technological terms across three components, and established the constraint that determines the architecture: because a continuous deformation of vertex positions leaves the simplicial complex unchanged, no vertex-motion optimizer can alter the Euler characteristic, and therefore structural repair must precede geometric refinement. It also defined precisely the limited sense in which the framework is adversarial.

### Objective 3, Design and Development of the Extension

Achieved. Chapters <a href="#ch:approach" data-reference-type="ref" data-reference="ch:approach">4</a> to <a href="#ch:implementation" data-reference-type="ref" data-reference="ch:implementation">6</a> designed and built the framework, namely a six-stage correction loop comprising structural repair, multi-view rendering, pluggable detection, projective grounding, composed refinement and a preservation guard. Four elements constitute the extended contribution, namely the grounding module that fuses per-vertex geometric judgement with visibility-tested view evidence; the sequencing of volumetric re-extraction before refinement; the geometry-preservation guard with symmetric thresholds, baseline seeding, rollback and monotone backoff; and the separation of per-vertex critic from per-mesh discriminator. The system was delivered as a working implementation with a command-line interface, two evaluation harnesses and an interactive web application.

### Objective 4, Evaluation of the Contribution

Substantially achieved, with one qualification that is stated plainly.

Chapter <a href="#ch:evaluation" data-reference-type="ref" data-reference="ch:evaluation">7</a> evaluated the framework through five experiments with appropriate statistical treatment, reporting topological and surface-accuracy metrics, avoiding both circularity and the distance-to-input trap, and setting out the threats to validity in full. Ground-truth recovery, component-wise ablation and a cross-generator survey were all completed.

The qualification concerns baselines. Objective 4 promises comparison against baseline models. Internal baselines were run, namely the null condition of doing nothing, and the pre-existing surface-local repair that this work extends, both on identical input, and the ablation’s cumulative structure makes each condition a baseline for the next. However, no published external method was reproduced as executable code, and one specific internal condition is absent, namely marching-cubes re-extraction alone, without the morphological closing, silhouette carve and area-ratio validation contributed here. Without that condition, the headline result remains consistent with the alternative explanation that voxelization in general, rather than this work’s contribution specifically, accounts for the improvement. This is the most significant evidentiary gap in the thesis, it is recorded in Section <a href="#sec:eval-baselines" data-reference-type="ref" data-reference="sec:eval-baselines">7.6.4</a> as well as here, and it is the first item of further work.

## Limitations

Correction is upper-bounded by generation. The framework corrects the geometry it is given; it cannot reconstruct shape the generator never produced. The qualitative case of Section <a href="#sec:eval-qualitative" data-reference-type="ref" data-reference="sec:eval-qualitative">7.10</a> demonstrates this directly. Topology was fully corrected, but the result remained a coarse, voxel-stepped approximation of its conditioning photograph, not a faithful reproduction of it.

The learned critic is bounded by its supervision. Because no corpus of per-vertex hallucination labels exists, the graph convolutional critic is trained by regression against the heuristic critic’s output. It can therefore approximate that function and localize more coherently, but cannot exceed it in accuracy. The reported correlation of 0.94 measures agreement with the heuristic, not accuracy against truth.

Sample sizes are small. Ten meshes in ground-truth recovery, eight in the ablation, eight from the commercial generator. Conclusions are correspondingly qualified, and the commercial-generator finding is deliberately stated as “no advantage in this sample” rather than as a stronger claim.

The synthetic corruption is modeled, not sampled. Defects were designed to resemble real generator failures rather than drawn from them, so Experiment A measures recovery from a plausible approximation of the problem.

The ground truth is simplified geometry. ModelNet10 solidified at grid 192 is computer-aided-design geometry, not real scanned objects, and the solidification requirement further restricts the corpus to chunky classes.

The multimodal detection path is non-functional in this configuration. Reported as a measured negative result rather than as a working component.

No human evaluation was conducted. The closest prior work conducts a 58-participant perceptual study; no comparable study was performed here.

Automated testing is inadequate. As reported in Section <a href="#sec:impl-testing" data-reference-type="ref" data-reference="sec:impl-testing">6.8</a>, the development smoke script contains no assertions and exercises none of the modules constituting the contribution. Verification relied on the evaluation harnesses and manual inspection.

## Problems Encountered

The problems below are recorded because they consumed substantial research time, because several affected measurements before they were found, and because each carries a transferable lesson.

### Silent Failures Were the Costliest Class

Three separate defects shared the property that the system continued to run and produce plausible output while being wrong. This class proved far more expensive than outright crashes.

Unmerged texture-seam vertices. The standard mesh-loading call does not weld vertices split along texture coordinates, so every textured mesh was read with wildly incorrect connectivity, an average of 160 connected components against a true value of 2, and 96% floater mass against approximately 0%. The defect is invisible on untextured meshes, so it survived until textured commercial output was first measured. Every commercial-generator figure computed before the fix was wrong. The lesson is that topological metrics are meaningful only on position-welded meshes.

Measuring code that was no longer the system. An earlier ablation harness invoked a single-pass refinement function that the pipeline had ceased to use, and consequently reported a score change of exactly zero on every row. The result looked like a negative finding about the method; it was in fact a measurement of dead code. The lesson is to route every experiment through the production entry point, so that the evaluated system and the deployed system cannot diverge.

Wrong interpreter, absent guidance. A package installed into the system Python rather than the project environment caused the image-guidance components to fail without error; the pipeline ran to completion with that contribution simply missing. The lesson is that an optional component that degrades silently is worse than one that fails loudly.

### Hardware Constraints as Engineering Problems

An instruction-set incompatibility. Recent builds of the inference runtime used for the multimodal detector are compiled for AVX-512, which the available processor does not implement; the model terminated at load with a hardware exception. The resolution was to pin the runtime to an earlier build, which is recorded in the dependency specification with the reason, because the failure mode gives no diagnostic pointing at the cause.

The memory ceiling. Four gigabytes of video memory prevented the use of the score-distillation generation framework the proposal specified, prevented full-precision multimodal inference, prevented compiled differentiable rasterization, and required serialized accelerator access because two concurrent generations would page against one another until neither completed. Each of these became an architectural decision rather than a compromise, as traced in Table <a href="#tab:constraints" data-reference-type="ref" data-reference="tab:constraints">1.2</a>.

### A Numerical Pathology in the Cotangent Laplacian

One mesh, under the cotangent-weighted condition of Experiment B, produced a single-condition wall-clock time measured in hours. The cotangent weight for an edge diverges as the area of an adjacent triangle approaches zero; the implementation floors the denominator to prevent division by zero but imposes no upper bound, so a degenerate sliver triangle can emit an enormous finite weight that dominates the rows of the operator it touches. The condition was excluded from timing analysis rather than reported as a result, and the correction, an angle-based clamp together with removal of degenerate faces before operator construction, is identified as further work. The episode is recorded because a numerical fragility of this kind is easy to overlook in a formulation that is mathematically standard.

### An Instructive Surprise About the Generator

The raw output of the local generator contained numerous internal shells, in one measured case, 26 nested surfaces reduced to one after correct extraction. These are invisible from every external viewpoint and therefore undetectable by any view-based method, including the multi-view detectors of this framework. Discovering this shaped the architecture materially. It is the single clearest justification for volumetric re-extraction, and it is why the framework does not rely on rendering as its primary detection modality.

## Further Work

Proposals are ordered by their value to the research claim.

1\. Complete the baseline comparison. Add a marching-cubes-only condition, namely re-extraction without the morphological closing, silhouette carve or area-ratio validation, and an unweighted Laplacian condition with no critic weighting and no repair. Together these would separate the contribution of this work from that of voxelization in general, closing the gap identified in Section <a href="#sec:eval-baselines" data-reference-type="ref" data-reference="sec:eval-baselines">7.6.4</a>. Reproducing an established mesh-repair method such as MeshFix or screened Poisson reconstruction as an external baseline would strengthen this further.

2\. Train the critic on genuine per-vertex labels. The synthetic corruptions already generated for Experiment A carry known per-vertex provenance, namely which vertices belong to an added floater, which lie on the boundary of a deleted patch, which constitute a buried shell. Retraining the graph convolutional critic against these labels under a binary objective, reporting average precision and area under the receiver-operating characteristic rather than correlation against a heuristic, would remove the ceiling identified in Section <a href="#sec:impl-critic" data-reference-type="ref" data-reference="sec:impl-critic">6.4.3</a>. Either outcome is informative.

3\. Stratify the ablation corpus by defect severity. Experiment B was conducted on near-clean meshes and was consequently a weak instrument. Splitting the corpus into defective and clean subsets by a stated rule, and reporting each separately, would isolate component contributions far more sharply and would also measure the guard’s “does no harm” property on clean input directly.

4\. Base the preservation guard on visible rather than total area. The guard currently measures total surface area, which includes interior shells. A future repair that legitimately deletes a buried shell would register as destruction and be wrongly rejected. Measuring silhouette area across rendered views, while retaining total area as a secondary signal, would remove this obstacle to further work on interior defects.

5\. Contrastive multimodal detection. Experiment D established that the detector’s output is dominated by a constant prior-driven response. Following the contrastive-decoding principle of 3D-VCD , the difference between the detector’s response on a mesh and on a deliberately corrupted copy of that mesh would cancel the constant component and retain only the geometry-sensitive part. The corruption operator already exists. A binary existence-question protocol in place of a calibrated severity, following 3D-POPE , is a cheaper first step and may alone restore discrimination.

6\. A dual-head critic. The defect classes divide along a natural axis, since floaters are discrete and bounded, while tunnels and interior shells are distributed and irregular. A single fixed blend serves both poorly. The dual-stream principle applied in a different domain by DEAR , namely separate branches for structurally stable and structurally disordered entities, fused rather than pre-blended, transfers directly, and can be evaluated using the per-defect-type labels that proposal 2 produces.

7\. Human evaluation. A perceptual study in which practitioners rate original and corrected meshes would test whether measured topological improvement corresponds to perceived usability, and would address the absence noted in Section <a href="#sec:limitations" data-reference-type="ref" data-reference="sec:limitations">8.4</a>.

8\. Engineering hardening. An automated test suite covering the loop, repair, guard, critic and grounding modules; the numerical clamp for the cotangent operator described in Section <a href="#sec:problems-encountered" data-reference-type="ref" data-reference="sec:problems-encountered">8.5</a>; and evaluation on scanned-object corpora once the watertight-target requirement can be relaxed.

## Summary

This thesis addressed geometric hallucination in generated three-dimensional assets, namely structure that a generator invented rather than inferred, arising because the objectives that supervise these systems are defined in two-dimensional pixel space and carry no representation of three-dimensional structure. It established that existing mitigation strategies cannot reach the residual defect class, since score-space methods act before a surface exists, and multimodal methods route spatial observations through language and correct through image-space losses that provably cannot alter topological invariants.

It proposed, built and evaluated Adversarial Geometric Distillation, a post-generation correction layer in which detection is geometry-native, grounding is projective rather than linguistic, and correction is structural before it is geometric, under a guard that cannot return a mesh worse than its input. Evaluation on ground truth showed a median Chamfer improvement of 34.0% (*p* = 0.0020), a 44% reduction in worst-case surface error relative to the pre-existing method, and watertight correct-topology output on 7 of 10 meshes where the pre-existing method produced none, while establishing that the contribution is topological correctness rather than marginal surface accuracy. A survey of 80 generations established the premise by measurement. Commercial generation has removed the visible defect class and not the invisible one.

Two components were measured and found not to work, and both are reported as such: the multimodal detector returns a constant severity irrespective of mesh condition, and image-text guidance produces no geometric change. Neither undermines the thesis. Both independently support its central architectural decision, because the defect class that dominates real generator output has almost no signature in any rendered view, which is precisely why correction must be grounded in geometry rather than appearance.

# REFERENCES

<div class="thebibliography">

99

M. Armandpour, A. Sadeghian, H. Zheng, A. Sadeghian, and M. Zhou, “Re-imagine the negative prompt algorithm: Transform 2D diffusion into 3D, alleviate Janus problem and beyond,” Apr. 2023, *arXiv*:2304.04968. doi: 10.48550/arXiv.2304.04968.

M. Attene, “A lightweight approach to repairing digitized polygon meshes,” *The Visual Computer*, vol. 26, no. 11, pp. 1393–1406, Nov. 2010. doi: 10.1007/s00371-010-0416-3.

M. Botsch and O. Sorkine, “On linear variational surface deformation methods,” *IEEE Trans. Visualization and Computer Graphics*, vol. 14, no. 1, pp. 213–230, Jan. 2008. doi: 10.1109/TVCG.2007.1054.

R. Chen, Y. Chen, N. Jiao, and K. Jia, “Fantasia3D: Disentangling geometry and appearance for high-quality text-to-3D content creation,” in *Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)*, Paris, France, Oct. 2023, pp. 22246–22256. doi: 10.1109/ICCV51070.2023.02033.

F. R. K. Chung, *Spectral Graph Theory*, CBMS Regional Conference Series in Mathematics, no. 92. Providence, RI, USA: American Mathematical Society, 1997.

M. Deitke *et al.*, “Objaverse: A universe of annotated 3D objects,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, Vancouver, BC, Canada, Jun. 2023, pp. 13142–13153. doi: 10.1109/CVPR52729.2023.01263.

M. Desbrun, M. Meyer, P. Schröder, and A. H. Barr, “Implicit fairing of irregular meshes using diffusion and curvature flow,” in *Proc. 26th Annu. Conf. Computer Graphics and Interactive Techniques (SIGGRAPH)*, Los Angeles, CA, USA, Aug. 1999, pp. 317–324. doi: 10.1145/311535.311576.

L. Downs *et al.*, “Google Scanned Objects: A high-quality dataset of 3D scanned household items,” in *Proc. IEEE Int. Conf. Robotics and Automation (ICRA)*, Philadelphia, PA, USA, May 2022, pp. 2553–2560. doi: 10.1109/ICRA46639.2022.9811809.

H. Fan, H. Su, and L. Guibas, “A point set generation network for 3D object reconstruction from a single image,” in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, Honolulu, HI, USA, Jul. 2017, pp. 2463–2471. doi: 10.1109/CVPR.2017.264.

M. Fiedler, “Algebraic connectivity of graphs,” *Czechoslovak Mathematical Journal*, vol. 23, no. 2, pp. 298–305, 1973.

I. J. Goodfellow *et al.*, “Generative adversarial nets,” in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 27, Montreal, QC, Canada, Dec. 2014, pp. 2672–2680.

J. Ho, A. Jain, and P. Abbeel, “Denoising diffusion probabilistic models,” in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, Dec. 2020, pp. 6840–6851.

J. Ho and T. Salimans, “Classifier-free diffusion guidance,” Jul. 2022, *arXiv*:2207.12598. doi: 10.48550/arXiv.2207.12598.

S. Hong, D. Ahn, and S. Kim, “Debiasing scores and prompts of 2D diffusion for view-consistent text-to-3D generation,” in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, New Orleans, LA, USA, Dec. 2023.

A. Jain, B. Mildenhall, J. T. Barron, P. Abbeel, and B. Poole, “Zero-shot text-guided object generation with dream fields,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, New Orleans, LA, USA, Jun. 2022, pp. 857–866. doi: 10.1109/CVPR52688.2022.00094.

H. Jun and A. Nichol, “Shap-E: Generating conditional 3D implicit functions,” May 2023, *arXiv*:2305.02463. doi: 10.48550/arXiv.2305.02463.

M. Kazhdan and H. Hoppe, “Screened Poisson surface reconstruction,” *ACM Trans. Graphics*, vol. 32, no. 3, pp. 1–13, Jun. 2013. doi: 10.1145/2487228.2487237.

B. Kerbl, G. Kopanas, T. Leimkühler, and G. Drettakis, “3D Gaussian splatting for real-time radiance field rendering,” *ACM Trans. Graphics*, vol. 42, no. 4, pp. 1–14, Jul. 2023. doi: 10.1145/3592433.

T. N. Kipf and M. Welling, “Semi-supervised classification with graph convolutional networks,” in *Proc. 5th Int. Conf. Learning Representations (ICLR)*, Toulon, France, Apr. 2017.

C.-H. Lin *et al.*, “Magic3D: High-resolution text-to-3D content creation,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, Vancouver, BC, Canada, Jun. 2023, pp. 300–309. doi: 10.1109/CVPR52729.2023.00037.

H. Liu, C. Li, Q. Wu, and Y. J. Lee, “Visual instruction tuning,” in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, New Orleans, LA, USA, Dec. 2023, pp. 34892–34916.

R. Liu, R. Wu, B. Van Hoorick, P. Tokmakov, S. Zakharov, and C. Vondrick, “Zero-1-to-3: Zero-shot one image to 3D object,” in *Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)*, Paris, France, Oct. 2023, pp. 9298–9309. doi: 10.1109/ICCV51070.2023.00853.

S. Liu, T. Li, W. Chen, and H. Li, “Soft rasterizer: A differentiable renderer for image-based 3D reasoning,” in *Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)*, Seoul, South Korea, Oct. 2019, pp. 7708–7717. doi: 10.1109/ICCV.2019.00780.

W. E. Lorensen and H. E. Cline, “Marching cubes: A high resolution 3D surface construction algorithm,” *ACM SIGGRAPH Computer Graphics*, vol. 21, no. 4, pp. 163–169, Jul. 1987. doi: 10.1145/37402.37422.

G. Metzer, E. Richardson, O. Patashnik, R. Giryes, and D. Cohen-Or, “Latent-NeRF for shape-guided generation of 3D shapes and textures,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, Vancouver, BC, Canada, Jun. 2023, pp. 12663–12673. doi: 10.1109/CVPR52729.2023.01218.

B. Mildenhall, P. P. Srinivasan, M. Tancik, J. T. Barron, R. Ramamoorthi, and R. Ng, “NeRF: Representing scenes as neural radiance fields for view synthesis,” in *Computer Vision – ECCV 2020*, Glasgow, U.K., Aug. 2020, pp. 405–421. doi: 10.1007/978-3-030-58452-8\_24.

A. Nichol, H. Jun, P. Dhariwal, P. Mishkin, and M. Chen, “Point-E: A system for generating 3D point clouds from complex prompts,” Dec. 2022, *arXiv*:2212.08751. doi: 10.48550/arXiv.2212.08751.

M. Ogunleye, E. Abdelrahman, and I. Lourentzou, “3D-VCD: Hallucination mitigation in 3D-LLM embodied agents through visual contrastive decoding,” Apr. 2026, *arXiv*:2604.08645.

R. Peng, K. Li, W. Zhang, C. Gao, X. Chen, and Y. Li, “Understanding and evaluating hallucinations in 3D visual language models,” Feb. 2025, *arXiv*:2502.15888. doi: 10.48550/arXiv.2502.15888.

B. Poole, A. Jain, J. T. Barron, and B. Mildenhall, “DreamFusion: Text-to-3D using 2D diffusion,” in *Proc. 11th Int. Conf. Learning Representations (ICLR)*, Kigali, Rwanda, May 2023.

A. Radford *et al.*, “Learning transferable visual models from natural language supervision,” in *Proc. 38th Int. Conf. Machine Learning (ICML)*, Jul. 2021, pp. 8748–8763.

R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, “High-resolution image synthesis with latent diffusion models,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, New Orleans, LA, USA, Jun. 2022, pp. 10684–10695. doi: 10.1109/CVPR52688.2022.01042.

T. Salimans, I. Goodfellow, W. Zaremba, V. Cheung, A. Radford, and X. Chen, “Improved techniques for training GANs,” in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 29, Barcelona, Spain, Dec. 2016, pp. 2234–2242.

K. Schwarz, A. Sauer, M. Niemeyer, Y. Liao, and A. Geiger, “VoxGRAF: Fast 3D- aware image synthesis with sparse voxel grids,” in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 35, New Orleans, LA, USA, Dec. 2022.

Y. Siddiqui *et al.*, “MeshGPT: Generating triangle meshes with decoder-only transformers,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, Seattle, WA, USA, Jun. 2024, pp. 19615–19625. doi: 10.1109/CVPR52733.2024.01855.

O. Sorkine, “Laplacian mesh processing,” in *Eurographics 2005 – State of the Art Reports*, Dublin, Ireland, Aug. 2005, pp. 53–70. doi: 10.2312/egst.20051044.

G. Taubin, “A signal processing approach to fair surface design,” in *Proc. 22nd Annu. Conf. Computer Graphics and Interactive Techniques (SIGGRAPH)*, Los Angeles, CA, USA, Aug. 1995, pp. 351–358. doi: 10.1145/218380.218473.

C. Tsalicoglou, F. Manhardt, A. Tonioni, M. Niemeyer, and F. Tombari, “TextMesh: Generation of realistic 3D meshes from text prompts,” in *Proc. Int. Conf. 3D Vision (3DV)*, Davos, Switzerland, Mar. 2024, pp. 1554–1563. doi: 10.1109/3DV62453.2024.00154.

H. Wang, X. Du, J. Li, R. A. Yeh, and G. Shakhnarovich, “Score Jacobian chaining: Lifting pretrained 2D diffusion models for 3D generation,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, Vancouver, BC, Canada, Jun. 2023, pp. 12619–12629. doi: 10.1109/CVPR52729.2023.01214.

H. Wang, J. Cao, J. Liu, X. Zhou, H. Huang, and R. He, “Hallo3D: Multi-modal hallucination detection and mitigation for consistent 3D content generation,” in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 37, Vancouver, BC, Canada, Dec. 2024.

P. Wang *et al.*, “Taming mode collapse in score distillation for text-to-3D generation,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, Seattle, WA, USA, Jun. 2024, pp. 9037–9047. doi: 10.1109/CVPR52733.2024.00863.

Z. Wang *et al.*, “ProlificDreamer: High-fidelity and diverse text-to-3D generation with variational score distillation,” in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, New Orleans, LA, USA, Dec. 2023, pp. 8406–8441.

F. Wilcoxon, “Individual comparisons by ranking methods,” *Biometrics Bulletin*, vol. 1, no. 6, pp. 80–83, Dec. 1945. doi: 10.2307/3001968.

T. Wu *et al.*, “Recent advances in 3D Gaussian splatting,” *Computational Visual Media*, vol. 10, no. 4, pp. 613–642, Aug. 2024. doi: 10.1007/s41095-024-0436-y.

Z. Wu *et al.*, “3D ShapeNets: A deep representation for volumetric shapes,” in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, Boston, MA, USA, Jun. 2015, pp. 1912–1920. doi: 10.1109/CVPR.2015.7298801.

J. Yang, K. Fogarty, F. Zhong, and C. Öztireli, “SYM3D: Learning symmetric triplanes for better 3D-awareness of GANs,” Jun. 2024, *arXiv*:2406.06432.

J. Yang *et al.*, “3D-GRAND: A million-scale dataset for 3D-LLMs with better grounding and less hallucination,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, Jun. 2025, pp. 29501–29512.

L. Zhou, Y. Yu, Z. Yi, and X. Xu, “Mitigating entity hallucinations in 3D radiology report generation via dual-stream alignment,” in *Proc. AAAI Conf. Artificial Intelligence*, 2026.

</div>

# Commands for Reproducing the Reported Results

Every quantitative result in Chapter <a href="#ch:evaluation" data-reference-type="ref" data-reference="ch:evaluation">7</a> is reproducible with the commands below. All are executed with the project’s primary virtual environment interpreter; no other interpreter should be used, for the reason given in Section <a href="#sec:problems-encountered" data-reference-type="ref" data-reference="sec:problems-encountered">8.5</a>. Neither of the two principal experiments requires an accelerator.

## Experiment A, Ground-Truth Recovery

Runtime approximately 10–20 minutes on the hardware of Table <a href="#tab:hardware" data-reference-type="ref" data-reference="tab:hardware">1.1</a>.

```
.venv\Scripts\python.exe scripts\gt_recovery_benchmark.py ^
    --classes sofa bed dresser monitor bathtub table ^
    --per-class 3 ^
    --voxel-resolution 160 ^
    --output-dir docs\reports\eval
```

Outputs are a per-mesh results file, the aggregate table reproduced as Table <a href="#tab:gt-results" data-reference-type="ref" data-reference="tab:gt-results">7.3</a>, and the two figures referenced in Section <a href="#sec:eval-gt" data-reference-type="ref" data-reference="sec:eval-gt">7.5</a>.

## Experiment B, Component-Wise Ablation

```
.venv\Scripts\python.exe src\ablation.py ^
    --input-dir  src\ablation_input ^
    --output-dir src\ablation_out ^
    --no-render
```

Outputs are per-condition, per-mesh rows from which Table <a href="#tab:ablation-results" data-reference-type="ref" data-reference="tab:ablation-results">7.5</a> is aggregated.

## Experiment C, Cross-Generator Defect Survey

```
.venv\Scripts\python.exe scripts\generator_survey.py
```

Scans every raw generated mesh already on disk under `server/_jobs`, grouped by generator, and writes a per-mesh CSV plus the aggregate summary reproduced as Table <a href="#tab:generator-survey" data-reference-type="ref" data-reference="tab:generator-survey">7.6</a> and Figure <a href="#fig:fig_7_3_generator_survey" data-reference-type="ref" data-reference="fig:fig_7_3_generator_survey">7.3</a>. No new generation calls are made.

## Single-Mesh Correction

```
.venv\Scripts\python.exe scripts\hallucination_free.py ^
    --mesh path\to\input.obj ^
    --reference-image path\to\photo.jpg ^
    --outer-iters 5 ^
    --num-views 8
```

## Interactive Application

```
.venv\Scripts\python.exe -m uvicorn server.app:app --port 8000
cd frontend && npm run dev
```

# Per-Mesh Ground-Truth Recovery Results

Table <a href="#tab:gt-results" data-reference-type="ref" data-reference="tab:gt-results">7.3</a> of Section <a href="#sec:eval-gt" data-reference-type="ref" data-reference="sec:eval-gt">7.5</a> reports aggregate values across the ten benchmark meshes. This appendix is reserved for the per-mesh breakdown, which is emitted as a results file by the command of Listing <a href="#lst:repro-a" data-reference-type="ref" data-reference="lst:repro-a">[lst:repro-a]</a>.

The per-mesh table should record, for each of the ten meshes, the object class and identifier; the face count of the ground-truth solid; Chamfer distance, HD95, normal consistency and mean angular error under each of the three conditions (corrupted, surface repair, volumetric repair); component count and absolute genus under each condition; whether the result is watertight; and, importantly, whether the area-ratio validation accepted or rejected the volumetric re-extraction.

That final column is what identifies the three graceful-degradation cases discussed in Section <a href="#sec:eval-gt" data-reference-type="ref" data-reference="sec:eval-gt">7.5</a>, and it should be reproduced here so that the self-rejection behavior can be verified per mesh rather than taken on the aggregate.

> *To be inserted from* `docs/reports/eval/gt_recovery_per_mesh.csv` *after the final benchmark run.*

# Extended Implementation Detail and Configuration Defaults

Table <a href="#tab:config-defaults" data-reference-type="ref" data-reference="tab:config-defaults">[tab:config-defaults]</a> records the configuration values used to produce every result in Chapter <a href="#ch:evaluation" data-reference-type="ref" data-reference="ch:evaluation">7</a>. They are given here rather than in Chapter <a href="#ch:implementation" data-reference-type="ref" data-reference="ch:implementation">6</a> so that the narrative of that chapter is not interrupted, and so that a reader reproducing the work has a single reference.

<div class="tabular">

lll **Parameter** & **Value** & **Governs**  
  
Outer iterations & 5 & Number of detect-refine cycles  
Rendered views & 8 & Camera count, Fibonacci sampling  
View resolution & 256 px & Render buffer size  
Repair schedule & Iteration 0 only & Repair is a rewrite, not an increment  
  
Voxel grid resolution & 160 & Re-extraction fidelity  
Morphological closing radius & 2 voxels & Maximum hole width bridged  
Accepted area-ratio band & \[0.4, 2.5\] & Validation of re-extraction  
Minimum component fraction & 0.002 & Floater removal threshold  
Hole filling & Disabled & Preserves legitimate openings  
  
Maximum geometry loss & 0.12 & Hard disqualification (destructive)  
Maximum geometry growth & 0.15 & Hard disqualification (crumpled)  
Geometry tolerance & 0.02 & Dead-band on the soft penalty only  
Fidelity weight & 2.0 & Weight of the soft penalty in the score  
  
Inner steps per outer iteration & 4 & Optimizer sub-steps  
Learning rate / decay & 0.10 / 0.9 & Step size schedule  
Smoothing / anchor balance & 0.5 / 0.5 & Initial *λ* split  
Adaptive end balance & 0.3 / 0.7 & Final *λ* split (fidelity-weighted)  
Displacement clamp & 0.006 & Fraction of bounding-box diagonal per step  
Cotangent weighting & Enabled & Area- and angle-aware smoothing  
  
Feature weights & 0.15 / 0.15 / 0.35 / 0.35 & Degree, edge length, curvature, component  
Graph convolution layers & 2 & Message-passing rounds  
Hidden width & 16 & Learned critic capacity  
Top fraction / dilation hops & *τ* / 1 & Region selection and connectivity preservation  
  
Maximum accepted score & 0.45 & Re-roll threshold  
Maximum attempts & 3 & Re-roll budget  
Applies to & Local generators only & Online service exposes no seed  
  
Ground-truth grid resolution & 192 & Higher than repair grid by design  
Sample points for distance metrics & 8000 & Chamfer and Hausdorff estimation  
Corruption, deleted faces & 6% & Hole injection  
Corruption, interior shell scale & 0.45 & Buried duplicate surface  

</div>

# User Guide for the Interactive Web Application

## Purpose

The application demonstrates the correction pipeline end to end and makes its intermediate stages observable. This matters for a system whose central claim is that the defects it addresses are invisible to ordinary visual inspection. The application allows a user to see the audit numbers change even when the rendered mesh looks unaltered.

## Operation

1.  Start the services using the commands of Listing <a href="#lst:repro-app" data-reference-type="ref" data-reference="lst:repro-app">[lst:repro-app]</a>, and open the client in a browser.

2.  Upload a photograph of a single object. Accepted formats are PNG, JPEG, WebP and BMP. A plain background produces the most reliable silhouette and therefore the strongest image grounding.

3.  Select a generator. The local option runs on the machine’s accelerator and is subject to the quality gate described in Section <a href="#sec:quality-gate" data-reference-type="ref" data-reference="sec:quality-gate">5.6.1</a>. The online option requires a configured API credential and consumes account credit per call.

4.  Set the correction parameters. The number of rendered views and the number of outer iterations are the two that most affect runtime. The defaults of Table <a href="#tab:config-defaults" data-reference-type="ref" data-reference="tab:config-defaults">[tab:config-defaults]</a> are appropriate for most inputs.

5.  Observe the run. Progress is streamed stage by stage, namely repair, render, detect, ground, refine, guard, for each iteration. If the quality gate rejects a generated sample, the re-roll is shown explicitly rather than hidden.

6.  Inspect the result. The original and corrected meshes are displayed side by side, with the audit reporting component count, genus, watertightness and the score trajectory across iterations. Both meshes can be downloaded.

## Interpreting the Output

Three points of guidance follow from the findings of Chapter <a href="#ch:evaluation" data-reference-type="ref" data-reference="ch:evaluation">7</a>.

Read the topology numbers, not the rendered appearance. The cross-generator survey established that the dominant defect class has almost no render signature. A corrected mesh that looks identical to its input may nevertheless have gone from genus 5 to genus 0.

An unchanged mesh is a valid outcome. If the guard determined that no iteration improved upon the input, the original is returned deliberately. This is the non-regression property described in Section <a href="#sec:stage-guard" data-reference-type="ref" data-reference="sec:stage-guard">4.5.6</a>, not a failure to run.

Correction cannot recover shape the generator never produced. If the generated mesh does not resemble the photograph, the appropriate action is to regenerate rather than to increase the iteration count, the precondition finding of Section <a href="#sec:eval-qualitative" data-reference-type="ref" data-reference="sec:eval-qualitative">7.10</a>.
