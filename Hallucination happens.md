The core idea

detect WHERE it's wrong  →  decide HOW to fix it  →  re-measure  →  repeat
A single vertex-smoothing pass is not enough, because hallucinations split into two kinds, and one kind can never be fixed by moving vertices.

Mechanism 1 — Structural repair (topology)
Fixes: floaters, disconnected blobs, holes, degenerate/duplicate faces, non-manifold surfaces.

These are topological defects — wrong connectivity, not wrong positions. No amount of moving vertices around changes how many separate pieces a mesh has or how many holes it contains. So they're corrected structurally in repair.py (repair_topology):

merge_vertices() first (TripoSR/exported meshes are often "polygon soup")
remove_small_components() — drops floating fragments outright (optimizer.py:102)
remove degenerate / duplicate faces
fill_holes() on small boundary loops
This is the only thing that actually reduces the component/genus part of the hallucination score.

Mechanism 2 — Grounded vertex refinement (the heart of it)
Fixes: spikes, surface noise, phantom bumps, jagged geometry — the positional errors.

This is a 3-step chain:

(a) Critic — where (critic.py): produces a per-vertex anomaly map in [0,1] from 4 features (degree, edge-length, curvature, floater score). High = "this vertex looks hallucinated."

(b) Grounding — gate (grounding.py): keeps the top-scoring ~10%, expands to whole regions, and fuses the multi-view detector signal, producing per-vertex weights w.

(c) Distillation energy — move (optimizer.py:154 refine_mesh): each vertex is nudged by


v ← v − lr · ( λ_geo · Lap(v)  +  λ_distill · (v − anchor) ) · w
λ_geo · Lap(v) — Laplacian (smoothing) term: pulls a vertex toward its neighbours' centroid → flattens spikes and noise.
λ_distill · (v − anchor) — distillation term: pulls back toward the original/repaired shape → prevents smoothing from destroying the real object.
· w — the gate: only flagged regions move; clean geometry is frozen.
So mitigation = a tug-of-war between "smooth away the hallucination" and "don't lose the true shape," applied only where the critic says it's needed. Guards (displacement clamping, learning-rate decay) keep it from exploding.

The loop closes the feedback
In the iterative path (loop.py), after refining it re-renders, re-detects, re-scores, then uses early-stopping + keep-best so it returns the best iterate rather than over-smoothing.

Hallucination	Mitigated by	Mechanism
Floaters / multi-body	remove_small_components()	structural (M1)
Holes / tunnels	fill_holes()	structural (M1)
Spikes / noise	λ_geo·Lap(v) gated by w	positional (M2)
Phantom bumps	critic-weighted smoothing	positional (M2)
Losing true shape	λ_distill·(v−anchor)	regulariser (M2)
The honest catch (your key finding)
On the TripoSR chair, the score stayed 0.630 → 0.630 even though surface curvature dropped 43% — because ~50% of that score is topological (genus 8, 2 components), and Mechanism 2 (vertex moves) structurally cannot touch it. That's exactly why Mechanism 1 (repair) is the open research lever, and why the current "distillation" term — a constant anchor pull — is the thing to upgrade into a real learned prior (SDS/GNN gradient).

This is all laid out with file anchors in docs/reports/Critic_Distillation_Flow.md. Want me to walk through one mechanism in more depth, or show it running on a mesh so you can see the before/after numbers?