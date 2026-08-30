# Presentation Script — Thesis Viva

**Deck:** `215519C_Presentation Thesis viva.pptx` (25 slides)
**Speaker:** N D G S Dissasekara (215519C)
**Slot:** 20 minutes presentation, questions after
**Pace:** ~48 seconds per slide average. Timings below are cumulative.

---

## How to use this script

Every slide has a **[SAY]** block, which is what you speak, and a **[NOTE]**
block, which is the reason a slide exists and the question it invites. Do not
memorise the [SAY] word for word. Learn the first sentence and the last sentence
of each slide exactly, and improvise the middle. The first sentence gets you
moving, the last sentence is your handover to the next slide.

Three rules for the room. Say the number, then say what it means. Never read a
table aloud, point at one row. When you reach a limitation, say it before an
examiner has to ask.

---

## Slide 1 — Title  ·  0:00 to 0:30

**[SAY]**

Good morning. My name is Giman Dissasekara, and this is my final year research,
Adversarial Geometric Distillation Based Mitigating Hallucinations in 3D Model
Generation, supervised by Professor Silva.

The one sentence version is this. Generative AI can now make a 3D model from a
single photograph, and those models look convincing, but they are frequently
broken as solid objects. My research measures that breakage and repairs it.

**[NOTE]** Do not linger. Thirty seconds maximum. Move on the word "repairs it".

---

## Slide 2 — Outline  ·  0:30 to 1:00

**[SAY]**

Here is the structure I will follow. I will spend most of the time on the novel
approach, the design, and the evaluation, because that is where the contribution
lies. The literature review and technology sections I will move through quickly.

**[NOTE]** Do not read all eleven items. Point at the three you will dwell on.
This slide buys you permission to go fast later.

---

## Slide 3 — The problem, and the four defect classes  ·  1:00 to 2:00

**[SAY]**

This is the core problem. AI-generated 3D models look correct, and are broken
underneath.

On screen are four ways a generated mesh can be wrong. Top left, floating
fragments, pieces of geometry disconnected from the object. Top right, spurious
handles, tunnels bored through a surface that should be closed. Bottom left, an
interior shell, an entire second surface buried inside the visible one. Bottom
right, the Janus artefact, where a face is duplicated on the back of the head.

Every one of these is invisible in a normal render. The object can be plausible
in every rendered view while being incoherent as a solid.

**[NOTE]** Point physically at each quadrant. This is your best slide for making
the problem feel real, so give it the full minute. If asked which is most common,
the answer is spurious handles.

---

## Slide 4 — Rendering cannot see three of the four  ·  2:00 to 3:00

**[SAY]**

Now, why has this not already been solved. Because the way we judge 3D quality is
by rendering it.

Of those four defects, a render catches one strongly. Floating fragments are
visible as detached blobs. Spurious handles are weak, you get subtle shading
differences only. Interior shells are invisible, a buried surface casts no
silhouette at all.

I measured this on eighty raw generator outputs, before any correction. For the
local model, the average mesh has twelve and a half percent of its surface area
sitting in disconnected floating fragments. But the median is under one percent,
so that average is carried by a minority of catastrophic cases. Floaters are
dramatic, and they are sporadic.

The handles are the opposite. Median absolute genus is six point two five for the
local model and seven point zero for the commercial one. So the typical generated
mesh carries six or seven phantom tunnels, and unlike the floaters that is not a
minority case, it is the norm. And none of them are visible in a render.

And this is the key point. CLIP and FID, the standard quality scores, are
computed on renders. They are not merely bad at detecting this, they are
structurally incapable of it.

**[NOTE]** "Structurally incapable" is a deliberate phrase, land it. This sets up
the whole thesis.

**[IF ASKED how you measured it]** `scripts/generator_survey.py` scans every raw
mesh under `server/_jobs/`, welds duplicate vertices, then calls the same
`compute_topology` function the correction loop uses, so the survey and the
pipeline cannot disagree. Floater mass is area weighted: one minus the largest
component's surface area over the total. Sixty six Shap-E, eight Tripo3D, six
TripoSR. Per mesh rows are in `docs/reports/eval/generator_survey.csv`.

---

## Slide 5 — Research question and objectives  ·  3:00 to 4:00

**[SAY]**

That leads to my research question. Can geometric hallucination be detected and
corrected after generation, using geometry itself as the signal?

The word after matters. I am not trying to build a better generator. I am
building a correction layer that runs on the mesh once it already exists.

Four objectives follow. Review the literature and the topological errors
generative pipelines produce. Study adversarial and distillation techniques for
detection and refinement. Design and develop the system with a critic guiding the
correction. And evaluate it quantitatively against baselines with significance
testing.

**[NOTE]** If asked why "after generation", the answer is on slide 8: it is the
only position that reaches closed commercial services.

---

## Slide 6 — How 3D generation arrived here  ·  4:00 to 4:45

**[SAY]**

Briefly, the background. 3D generation moved from neural radiance fields, to
score distillation, to fast feed forward models like Shap-E.

Each step improved resolution, speed and visual fidelity. But look at what was
being optimised at every stage. Every step optimised how the object looks. None
optimised whether the surface is a valid solid.

**[NOTE]** Forty five seconds. Do not narrate the whole timeline, state the
pattern and move.

---

## Slide 7 — Why the dominant method is geometrically blind  ·  4:45 to 5:45

**[SAY]**

Here is why, concretely. This is the score distillation gradient, the objective
behind most text to 3D and image to 3D generation.

Read the terms. The denoiser is a 2D image network trained only on pictures. The
thing being rendered is a 2D projection. The gradient back propagates image error
into shape parameters.

Not one term in this equation is a function of 3D topology. There is no genus in
it, no component count, no Euler characteristic. The objective simply cannot see
the defect class I just showed you.

**[NOTE]** Do not derive the equation. Point at the render term and the denoiser
term only. If pushed on SDS details, the answer is that the prior is a density
over pixel space, not over valid solids.

---

## Slide 8 — The research gap  ·  5:45 to 6:45

**[SAY]**

So what has prior work done, and what has it left. Four structural limitations.

First, the objective is geometry blind, as we just saw. Second, no prior method
produces a per vertex correction signal derived from 3D analysis, the signal is
global. Third, there is a semantic bottleneck. Methods that add a vision language
model collapse a spatially located observation into a text string, which throws
away the coordinates of the defect. Fourth, and this one is architectural, every
reviewed mitigation edits the generation process itself.

Hallo3D is the closest prior work, and it illustrates all four. It needs control
of the generator and judges in image space. It cannot be applied to a mesh you
were simply handed, which is the growing case for assets from commercial
services.

**[NOTE]** The fourth limitation is the one that justifies your positioning. Say
it slowly.

---

## Slide 9 — Why vertex movement can never fix topology  ·  6:45 to 8:00

**[SAY]**

This next result is the theoretical core of the thesis, and it dictates the
architecture.

Take any optimiser that moves vertex positions while leaving the face set
unchanged. That describes score distillation, CLIP guidance, and Laplacian
smoothing, essentially every gradient based correction.

Then the Euler characteristic, the genus, and the component count are all
unchanged. The proof is short. Every one of those invariants is a function of the
face set alone. The edges are derived from the faces, so the counts do not move.
The adjacency graph keeps its arcs, so connectivity does not change. The edge to
face incidence test is unchanged, so watertightness does not change.

The consequence is strong. Topological defects lie outside the reachable set of
any optimiser that only moves vertices. No learning rate and no number of
iterations changes this.

Therefore a correction layer must contain a channel that rewrites the face set.
That is not a design preference, it is forced.

**[NOTE]** Give this the full seventy five seconds. It is your strongest slide.
Expect a question here. If asked "is this novel?", say the mathematics is
elementary, the contribution is recognising that it rules out the entire class of
existing correction methods.

---

## Slide 10 — Technology adopted  ·  8:00 to 8:45

**[SAY]**

Quickly, the stack. trimesh and NumPy for exact mesh combinatorics. SciPy and
NetworkX for components and Laplacian spectra in linear time. scikit-image
marching cubes for re extraction, chosen because it emits a closed surface by
construction, which is what actually repairs genus. PyTorch and torch-geometric
for the learned critic. Three generators, two open and local, one closed
commercial API.

One point worth noting. The entire evaluation path runs on CPU. A GPU is optional
and used only by the diffusion prior.

**[NOTE]** Forty five seconds. Do not read the table. Say the marching cubes line
and the CPU line, they are the two that matter.

---

## Slide 11 — Adversarial Geometric Distillation  ·  8:45 to 9:45

**[SAY]**

Here is the approach. The hypothesis is that geometric hallucinations are
corrected more effectively when both detection and correction are expressed as
spatial quantities on the mesh, rather than mediated through a semantic or image
space channel.

Following directly from the proposition, the system has two channels.

The geometric channel moves vertices. Anchored Laplacian smoothing, and
optionally CLIP and diffusion guidance. It corrects position, smoothness and
surface noise. By the proposition, it provably cannot change topology.

The topological channel rewrites the face set. Floater removal, hole filling, and
volumetric re extraction. These are discrete operations, not gradient steps. This
is the only channel that can reach a topological defect.

A word on the name. The framework borrows the critic versus refinement feedback
structure from adversarial training, but there is no min max optimisation and no
generator in the loop. I state that explicitly in the thesis so the contribution
is not misjudged.

**[NOTE]** The naming caveat pre-empts a very likely examiner question. Do not
skip it.

---

## Slide 12 — A defect you cannot see, you can still count  ·  9:45 to 10:30

**[SAY]**

The detection side rests on one idea. A defect you cannot see, you can still
count.

The Euler characteristic is vertices minus edges plus faces, and for a closed
surface it equals two minus twice the genus. So genus zero is a sphere, what a
solid object should be. Genus one is a torus, one handle. And the mean of the
corrupted meshes in my benchmark is six thousand two hundred.

Counting vertices, edges and faces costs nothing, and needs no render at all. The
defect becomes a number, and a number can be optimised against.

**[NOTE]** If asked about the 6209 figure, be honest: it is a defect index, not
6209 literal handles. Open boundaries and extra components inflate it through the
closed surface formula. It is monotone in defect severity and reaches exactly
zero only for a clean closed shell, which is what an optimisation target needs.

---

## Slide 13 — Six stages, repeated until the score stops improving  ·  10:30 to 11:30

**[SAY]**

This is the correction loop. Six stages, repeated.

Topology repair first, then render, then detect across views, then ground those
detections onto vertices, then refine, then score and decide whether to continue.

The ordering is not arbitrary. Repair comes before refinement precisely because
of the proposition. Smoothing cannot fix topology, so the topology has to be
fixed first, otherwise the smoother is polishing a broken object.

And the loop keeps the best iterate, not the last. If no iteration beats the
input, the input is returned unchanged.

**[NOTE]** If asked how the loop terminates: it stops on one of three conditions,
the iteration budget, no improvement beyond a tolerance for two consecutive
iterations, or four consecutive rejections by the guard. In practice a run
configured for twelve iterations typically stops at four or five.

---

## Slide 14 — Stage 1, repair  ·  11:30 to 12:15

**[SAY]**

Stage one is where the topological channel does its work, and the contrast with
prior art is the point.

Surface local repair, on the left, deletes small components and fills boundary
loops triangle by triangle. It works only on the surface it is given. It cannot
remove a handle passing through the interior, and it cannot delete a shell buried
inside the object, because neither of those has a clean boundary rim to fill.

Volumetric re extraction, on the right, voxelises the mesh, flood fills from
outside to find the true interior, closes hairline gaps morphologically, and then
re extracts a single surface with marching cubes. Because marching cubes emits a
closed isosurface by construction, interior shells and handles simply cease to
exist.

**[NOTE]** "Cease to exist" is the line. If asked about the cost, be honest:
re extraction resamples the whole surface, so it can slightly corrugate a surface
that was already flat. That is on the further work slide.

---

## Slide 15 — The critic, and grounding it on the surface  ·  12:15 to 13:15

**[SAY]**

This is the detection side, and it is where the per vertex signal comes from.

Every vertex gets four anomaly features. Degree irregularity, edge length
anomaly, curvature deviation from its neighbours, and a floater score based on
how small its connected component is. All four are computed from geometry alone,
with no render involved.

A two layer graph convolutional network is then trained to distil that heuristic,
so that neighbouring defective vertices score together rather than
independently.

Then grounding. Detectors that look at rendered views produce one severity per
view, which is useless until it names vertices. So each view severity is
projected back onto the vertices that camera can actually see, under a visibility
test, and accumulated by maximum.

On the numbers, four hundred meshes for critic training and validation, and a
mean per mesh Pearson correlation of zero point eight five on a hundred held out
meshes.

**[NOTE]** The critic figure is 0.85, not the 0.94 in the current thesis draft.
If asked about the discrepancy, say the 0.94 was measured on unwelded meshes,
which inflates correlation because duplicate vertices carry identical features;
0.85 is the welded number and it is the one that describes deployment. Say you
are correcting the text.

---

## Slide 16 — Refine where broken, and never regress  ·  13:15 to 14:15

**[SAY]**

Stage five and six. The update rule combines Laplacian smoothing, which removes
hallucinated high frequency structure, with an anchor term that acts as a
fidelity spring back to the input so the shape does not drift.

The critical part is the per vertex weight at the end. A vertex whose weight sits
at the floor does not move at all. That is the spatial precision a global image
space loss simply cannot express, and it is the direct answer to the second
limitation I identified.

Then the guard. Any iterate that loses more than twelve percent of surface area,
or grows more than fifteen percent, is disqualified. And because the untouched
input is always entered as a candidate, the returned mesh is never scored worse
than the input. Non regression is structural, not empirical.

**[NOTE]** Say the honest caveat if there is time, and definitely if asked: at
N equals 23 the guard never actually fired, so the property is untested rather
than confirmed. Volunteering this reads far better than being caught by it.

---

## Slide 17 — Evaluation strategy  ·  14:15 to 15:00

**[SAY]**

Now evaluation, and I want to be explicit about the design, because there are two
traps here.

The first trap is measuring the loop against its own objective, which would make
any improvement circular. The second is comparing a repaired mesh to a generator
output that was never correct in the first place, so you have no ground truth.

The design avoids both. I take a known watertight solid, corrupt it with
controlled defects, repair it, and measure how much of the true shape returns.
And I include a null condition and an ablated control, so the stages I contributed
are isolated from voxelisation alone.

Five experiments follow from that. I will cover A, B, C and D.

**[NOTE]** This slide buys you enormous credibility. Do not rush it.

---

## Slide 18 — Experiment A, ground truth recovery  ·  15:00 to 16:00

**[SAY]**

Experiment A. Twenty three meshes, error to ground truth, in normalised units so
objects of different sizes are comparable.

Look at the last column against the first. Chamfer distance falls from zero point
zero four zero to zero point zero two four. Worst case error, HD95, more than
halves. Normal consistency rises from zero point seven nine to zero point nine
zero.

But the topological row is the one that matters most. Surface local repair, the
middle column, reduces absolute genus from six thousand two hundred to two
hundred and seventy six, which looks like a large improvement, and still produces
zero watertight meshes out of twenty three. Volumetric re extraction produces
eighteen.

That contrast is the proposition showing up in data. Only the channel that
rewrites faces reaches a closed surface.

**[NOTE]** Point at the watertight row. Do not read the table top to bottom.

---

## Slide 19 — Statistical significance  ·  16:00 to 17:00

**[SAY]**

Is that difference real, or is it twenty three lucky meshes. I tested it with a
paired Wilcoxon signed rank test.

Paired, because the same meshes are compared under different conditions.
Non parametric, because with a sample of twenty three I cannot justify assuming
the per mesh errors are normally distributed, and Chamfer errors are bounded
below at zero and skewed.

Against the corrupted input, a median improvement of thirty nine percent, p below
zero point zero zero zero one, and a rank biserial effect size of plus one point
zero zero. That effect size means every single one of the twenty three meshes
improved. It is a perfect ordering, not an average with winners and losers.

Against surface local repair, ten point three percent, p equals zero point zero
one two, a moderate to large effect.

And the third row is a control I ran deliberately. My full pipeline against plain
marching cubes with none of my contributed stages. It is not significant. My
closing and validation stages do not buy a Chamfer advantage over naive
voxelisation. I report that because it is true, and because a test that could only
ever flatter the method is not a test.

**[NOTE]** The third row is your integrity moment. Say it without apology. If an
examiner presses, add that the contributed stages do buy normal consistency and
angular error, just not Chamfer.

---

## Slide 20 — Ablation, and what commercial generators actually fix  ·  17:00 to 18:00

**[SAY]**

Experiments B and C together.

B is an ablation on eight real generator outputs. All three critic variants, the
heuristic, the cotangent weighted, and the learned one, gave identical topology
and changed the loop score on zero of eight meshes. Adding volumetric
re extraction cut mean components from two point one to one point four and
changed the score on six of eight. The honest reading is that on this corpus the
measurable gain comes from the topological channel, not from the learned critic.
I will come back to why in the limitations.

C is a survey of eighty raw generations across three generators, and it produced
the result I find most interesting. The commercial service has genuinely solved
one defect class and not the other. Floaters are essentially eliminated,
components fall from five point one to two point zero. But its median absolute
genus is seven point zero, against six point two for the free local model, and
seventy five percent of its meshes still carry genus above two.

So commercial 3D generation is not free of hallucination. It is free of the
hallucinations a human notices in a thumbnail, which is exactly the selection
pressure that visual quality metrics apply.

**[NOTE]** That last sentence is the best line in the talk. Pause after it.

---

## Slide 21 — A negative result, and threats to validity  ·  18:00 to 18:45

**[SAY]**

Experiment D was intended to test whether a multimodal language model could
detect these defects from rendered views. It returned a severity of zero point
one zero zero on all eighteen mesh and view pairs. The same value for a clean
mesh and for a mesh shattered into fifteen disconnected pieces. I verified it was
not a parse failure default, because none of the fallback values is that number.

I report it in full because it independently motivates the geometry first
architecture. A fixed length linguistic response cannot carry a correction field
over thousands of vertices.

On threats to validity. The ground truth is simplified geometry, so thin structure
is out of scope and the guard was never exercised. No external baseline was
reproduced. The samples are small. Each is handled explicitly, and the topological
metrics are treated as the robust headline because they do not depend on how the
target was constructed.

**[NOTE]** Forty five seconds, this is dense. If you are behind schedule, cut the
threats paragraph and let the slide speak.

---

## Slide 22 — Contributions, and objectives met  ·  18:45 to 19:20

**[SAY]**

To summarise the contributions, mapped to the four objectives.

A defect taxonomy, four classes each tied to a measurable topological quantity. A
render free detector that finds defects no rendered view exposes. Volumetric
repair inside a guarded loop, so the output is never worse than the input. And an
evaluation with ground truth, a null condition, an ablated control, significance
tests, and negative results reported.

The headline numbers. Thirty nine percent median Chamfer recovery. Eighteen of
twenty three meshes returned watertight where surface repair returned none. Mean
absolute genus from six thousand two hundred down to twenty four.

**[NOTE]** All four objectives met. Say that phrase explicitly, examiners are
listening for it.

---

## Slide 23 — Limitations and further work  ·  19:20 to 19:50

**[SAY]**

The limitations, stated plainly.

The ground truth is chunky furniture, so thin structure is out of scope. The
ablation corpus was not stratified by defect severity, which is exactly why the
critic variants were indistinguishable, they were all tested on meshes that
barely needed a critic. The guard was never exercised. Volumetric re extraction
can corrugate a surface that was already flat, and my acceptance test is area
based, which is by construction blind to corrugation. And semantic mismatch, where
the generator makes the wrong object entirely, is out of scope, because that needs
regeneration rather than repair.

Each maps to a piece of further work, the most valuable being a normal fidelity
criterion in the acceptance test, and reproducing an external baseline.

The overall conclusion is that topological correctness, not surface accuracy, is
the axis on which correction of generated 3D assets should be judged.

**[NOTE]** Naming the corrugation problem yourself is important. It is a real
defect I found in my own pipeline, and volunteering it is far stronger than
having it discovered.

---

## Slide 24 — Key references  ·  19:50 to 20:00

**[SAY]**

These are the principal sources. The full bibliography is in the thesis.

**[NOTE]** Five seconds. Do not read references aloud.

---

## Slide 25 — Thank you  ·  20:00

**[SAY]**

To close. A generated mesh that looks right is not the same as a mesh that is
right. This work makes that difference measurable, and then closes it.

Thank you. I am happy to take questions.

---

# Anticipated questions

**Why is this adversarial if there is no min max training?**
It borrows the critic versus refinement feedback structure, not the training
procedure. There is no generator in the loop and the critic is fitted by
regression, not adversarially. This is stated explicitly in Chapter 3 so the
contribution is not misjudged.

**Your genus of 6209 cannot be 6209 handles.**
Correct, it is not. The implementation uses the closed surface formula, so open
boundaries add half each and extra components shift it. It should be read as a
topological defect index. It is monotone in defect severity and reaches exactly
zero only for a clean closed shell, which is the property an optimisation target
needs.

**The learned critic showed no measurable benefit. Why keep it?**
On that corpus it did not, and I report that. The corpus was not stratified by
defect severity, so all eight meshes were relatively clean and the critic had
little to localise. Testing it on defect stratified data is the first item of
further work. I am not claiming a benefit the data does not show.

**Why Wilcoxon rather than a t-test?**
The observations are paired, the same meshes under different conditions, and with
N equal to 23 I cannot reliably verify normality. Chamfer errors are bounded below
at zero and right skewed. Wilcoxon assumes only symmetry of the differences and
ranks rather than uses magnitudes, so one badly corrupted outlier cannot dominate.

**Why ModelNet10 and not Objaverse, as the proposal said?**
The benchmark requires a watertight ground truth target. ModelNet solidifies
cleanly. Scanned and artist authored corpora are predominantly open thin shells
that resist clean solidification, which is exactly the class the benchmark already
has to exclude. The substitution is recorded as a deviation in the threats
section, with its validity cost.

**Can your system fix a mesh that is simply the wrong object?**
No, and it should not be expected to. A chair with three legs instead of four has
one component, genus zero, and is watertight, so it scores perfectly on every
metric I use. The anchor term also holds the result near the input it was given.
Correcting that requires regeneration, not repair. My objectives are scoped to
geometric and topological correctness, so it is out of scope by definition.

**Where is the statistical evaluation in the framework code?**
It is deliberately not in the framework. The framework corrects one mesh; the
significance testing compares populations across conditions and lives in a
separate evaluation harness. Keeping them separate is what stops the system under
test from influencing its own evaluation.

**Does your loop always run all the configured iterations?**
No. The configured count is a ceiling. The loop stops early on convergence, when
no iteration improves the score beyond a tolerance for two consecutive rounds, or
when the guard rejects four consecutive edits. A run configured for twelve
typically terminates at four or five.

**What happens if the repair makes the mesh worse?**
For the refinement stage it cannot, because the untouched input is always a
candidate and the loop returns the best scoring one. The repair stage is
deliberately outside that guard, and I have found a real case where volumetric
re extraction corrugates a flat panel while improving its topology. The fix is a
normal fidelity term in the acceptance test, which is in further work.

---

# Timing checkpoints

| At slide | Should be at | If behind |
|---|---|---|
| 5  (Objectives) | 4:00 | cut slide 6 to two sentences |
| 9  (Proposition) | 8:00 | shorten slide 10 to the CPU line |
| 13 (Pipeline) | 11:30 | merge 15 and 16 verbally |
| 18 (Experiment A) | 16:00 | cut the threats block on 21 |
| 22 (Contributions) | 19:20 | skip 24, go straight to close |

**If you have only 15 minutes:** drop slides 6, 10 and 21, and compress 20 to the
commercial generator finding alone. The argument survives intact.
