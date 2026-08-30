# Topological and Surface Metrics — How They Are Measured

**Scope.** This document explains, in plain English plus exact mathematics, the four metrics used in this project to detect and quantify 3D hallucination:

| # | Metric | Type | Question it answers | Good value |
|---|--------|------|--------------------|-----------|
| 1 | **Connected components** (`C`, Betti-0) | Topological | "Is the object one solid piece, or does it have floating debris?" | `1` |
| 2 | **Genus** (`g`, tunnels/handles) | Topological | "How many holes/tunnels pierce the surface?" | `0` |
| 3 | **Watertightness** (boolean) | Topological | "Is the surface sealed, with no gaps?" | `True` |
| 4 | **Chamfer Distance** (`CD`) | Surface / geometric | "How far is this surface from a reference surface?" | `0` |

Metrics 1–3 are **intrinsic** — they need only the mesh itself, no ground truth. Metric 4 is **extrinsic** — it needs a second mesh to compare against.

Implementations live in:
- [src/discriminator.py](../src/discriminator.py) — `compute_topology()` (components, Euler, genus)
- [src/refinement/repair.py](../src/refinement/repair.py) — `_count_components()`, `_genus()`, watertight check
- [src/geometry_metrics.py](../src/geometry_metrics.py) — `chamfer_distance()`
- [scripts/gt_recovery_benchmark.py](../scripts/gt_recovery_benchmark.py) — normalisation so CD is comparable across objects

---

## 0. Notation and Mesh Preliminaries

A **triangle mesh** is a pair `M = (V, F)`:

- `V = {v₁, …, v_n}`, `vᵢ ∈ ℝ³` — the **vertices** (points in space).
- `F ⊆ V × V × V` — the **faces** (triangles), each face storing three vertex *indices*.
- `E` — the **edges**, derived from `F`: every triangle `(i, j, k)` contributes the three edges `{i,j}, {j,k}, {i,k}`.

We write the counts as:

$$ |V| = n_v, \qquad |E| = n_e, \qquad |F| = n_f $$

**Critical detail — unique edges.** An edge is a *set* `{i, j}`, not an ordered pair. Two triangles sharing an edge must contribute it **once**, not twice. In code this means using `mesh.edges_unique` (trimesh sorts each pair so `(3,7)` and `(7,3)` collapse to one), never `mesh.edges` (which has `3 × n_f` entries). Every formula below breaks if you get this wrong.

```python
mesh.edges          # (3 * n_f, 2)  — one directed edge per face-corner. DO NOT COUNT THESE.
mesh.edges_unique   # (n_e, 2)      — deduplicated, sorted. This is n_e.
```

### 0.1 The vertex-welding prerequisite

Most exported meshes (OBJ especially) are **polygon soup**: the same 3D point is stored many times because each face owns private copies of its vertices, or because a UV/texture seam splits it. To the connectivity algorithms these duplicates are *different* vertices, so a perfectly solid chair can report 160 components and an enormous genus.

Therefore **every metric below is only valid after welding**:

```python
repaired.merge_vertices(merge_tex=True, merge_norm=True)
```

The flags are not optional. Trimesh's default `merge_vertices()` treats vertices with different UV coordinates or normals as distinct even when they sit at identical positions — which is precisely the texture-seam case, so the default call is a silent no-op on exactly the meshes that need it. This is enforced in [repair.py:556-569](../src/refinement/repair.py#L556-L569).

**Rule of thumb:** if a metric returns an absurd number, suspect unwelded vertices before suspecting the geometry.

---

## 1. Connected Components (`C`)

### 1.1 In simple English

Imagine you could only walk along the edges of the mesh, like walking along the wires of a wireframe model. Start at any vertex and walk everywhere you possibly can. The set of vertices you can reach is **one component**. If some vertices remain unreachable, there is more than one component — the mesh is in separate pieces.

A clean single object has `C = 1`. `C = 5` means one main body plus four **floaters** — disconnected blobs of geometry that a generative model hallucinated in empty space.

### 1.2 Mathematical definition

Build the **vertex adjacency graph** `G = (V, E)` where the nodes are vertices and the arcs are the mesh's unique edges. Define the reachability relation `~`:

$$ u \sim w \iff \exists \text{ a path } u = p_0, p_1, \dots, p_k = w \text{ with } \{p_{t}, p_{t+1}\} \in E $$

`~` is an equivalence relation (reflexive, symmetric, transitive), so it partitions `V` into disjoint equivalence classes. Then:

$$ C = |V / \sim| \;=\; \text{number of equivalence classes} \;=\; b_0(M) $$

`b₀` is the **zeroth Betti number**, the standard topological name for "number of connected pieces".

**Equivalent algebraic definition.** Let `A` be the `n_v × n_v` adjacency matrix (`A_{ij} = 1` if `{i,j} ∈ E`, else `0`), `D = diag(deg(v₁), …, deg(v_n))` the degree matrix, and `L = D − A` the **graph Laplacian**. Then:

$$ C = \dim \ker(L) = \#\{\lambda_i(L) = 0\} $$

The number of zero eigenvalues of the Laplacian equals the number of components. This is why [discriminator.py](../src/discriminator.py) also tracks the **Fiedler value** `λ₂` (second-smallest eigenvalue): if `λ₂ ≈ 0` the mesh is on the verge of falling apart even when it is technically connected.

### 1.3 How the code measures it

Two equivalent implementations are used:

**(a) SciPy sparse graph** — [repair.py:120-135](../src/refinement/repair.py#L120-L135), the fast path:

```python
def _count_components(mesh: trimesh.Trimesh) -> int:
    edges = mesh.edges_unique
    n = mesh.vertices.shape[0]
    if n == 0:
        return 0
    if len(edges) == 0:
        return n                      # no edges → every vertex is its own island
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    A = csr_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
        shape=(n, n),
    )
    n_comp, _ = connected_components(A, directed=False)
    return int(n_comp)
```

`connected_components` runs a breadth-first sweep: `O(n_v + n_e)` time, linear in mesh size.

**(b) NetworkX** — [discriminator.py:63-64](../src/discriminator.py#L63-L64):

```python
import networkx as nx
num_components = nx.number_connected_components(mesh.vertex_adjacency_graph)
```

This is used deliberately instead of `mesh.split()`, which deep-copies geometry per component and crashes on large meshes.

### 1.4 Worked example

**Input:** two unit cubes, one at the origin and one translated to `x = 5`, saved into a single OBJ.

| Quantity | Value |
|---|---|
| `n_v` | 16 (8 per cube) |
| `n_e` | 36 (18 per triangulated cube) |
| Edges linking cube A to cube B | 0 |

Walking from any vertex of cube A can never reach cube B, so:

$$ C = 2 $$

```python
import trimesh, numpy as np
a = trimesh.creation.box()
b = trimesh.creation.box(); b.apply_translation([5, 0, 0])
m = trimesh.util.concatenate([a, b])
m.merge_vertices(merge_tex=True, merge_norm=True)

print(_count_components(m))   # → 2
```

**Interpretation in the pipeline:** the floater-removal stage keeps only components whose face count exceeds a fraction of the largest component's, driving `C → 1`. In [gt_recovery.csv](reports/eval/gt_recovery.csv), the `sofa_0681` case goes `8 → 2` under surface repair and `8 → 1` under voxel repair.

### 1.5 Per-vertex variant (used by the critic)

The GNN critic does not just count components; it scores every vertex by how small *its* component is — [critic.py:232-254](../src/critic.py#L232-L254):

$$ \text{floater}(v) = \operatorname{clip}\!\left(1 - \frac{|\,\mathcal{C}(v)\,|}{\max_j |\mathcal{C}_j|},\; 0,\; 1\right) $$

where `𝒞(v)` is the component containing `v`. A vertex on the main body scores `0`; a vertex on a 20-vertex speck next to a 50 000-vertex body scores `≈ 0.9996`. This turns a single global integer into a dense per-vertex signal the network can learn from.

---

## 2. Genus (`g`)

### 2.1 In simple English

Genus counts **handles** or **tunnels** — holes that go *all the way through* the object.

- A ball, a cube, a spoon → `g = 0`
- A donut, a coffee mug (the handle), a wedding ring → `g = 1`
- A pair of glasses frame (two lens holes) → `g = 2`

The classic test: could you dip the object in water and pass a string through a passage that comes out the other side? Each such independent passage is one genus.

For a hallucinated mesh, high genus means the generator has punched spurious tunnels through the object — a sofa with 40 tunnels bored through its cushions is geometrically wrong even if it renders acceptably from the front.

### 2.2 Mathematical definition

Genus is derived from the **Euler characteristic**, one of the oldest invariants in topology:

$$ \boxed{\chi = n_v - n_e + n_f} $$

χ is a *topological invariant*: bend, stretch, or re-triangulate the surface however you like, and χ does not change. Only cutting or gluing changes it.

For a **closed, orientable, connected** surface, the **Euler–Poincaré formula** relates χ to genus:

$$ \boxed{\chi = 2 - 2g} \qquad \Longleftrightarrow \qquad \boxed{g = \frac{2 - \chi}{2}} $$

Extended forms you need when the assumptions fail:

| Situation | Formula |
|---|---|
| Closed, orientable, connected | `χ = 2 − 2g` |
| Closed, orientable, `C` components | `χ = 2C − 2g_total`  →  `g = C − χ/2` |
| With `b` boundary loops (open surface) | `χ = 2 − 2g − b` |
| Betti numbers | `χ = b₀ − b₁ + b₂`, and for a closed orientable surface `b₁ = 2g` |

### 2.3 How the code measures it

[repair.py:109-117](../src/refinement/repair.py#L109-L117) and [discriminator.py:70-78](../src/discriminator.py#L70-L78) both use the connected single-shell form:

```python
def _genus(mesh: trimesh.Trimesh) -> float:
    """Estimate genus from the Euler characteristic (V - E + F = 2 - 2g)."""
    n = int(mesh.vertices.shape[0])
    if n == 0:
        return 0.0
    e = int(len(mesh.edges_unique))     # unique edges — see §0
    f = int(mesh.faces.shape[0])
    euler = float(n - e + f)
    return float((2.0 - euler) / 2.0)
```

Cost: `O(n_f)` — just three counts. This is the cheapest meaningful defect signal available, which is why it is polled every iteration of the refinement loop.

### 2.4 Worked examples

**(a) Triangulated cube (topological sphere)**

| | |
|---|---|
| `n_v` | 8 |
| `n_f` | 12 (each square face split into 2 triangles) |
| `n_e` | 18 (12 cube edges + 6 face diagonals) |

$$ \chi = 8 - 18 + 12 = 2 \quad\Rightarrow\quad g = \frac{2-2}{2} = 0 \;\checkmark $$

**(b) Triangulated torus**

Take a 3×3 grid on a periodic (wrap-around) domain — the standard hand-checkable torus triangulation:

| | |
|---|---|
| `n_v` | 9 |
| `n_f` | 18 (each grid square split into 2 triangles) |
| `n_e` | 27 (9 horizontal + 9 vertical + 9 diagonal, all wrapping) |

$$ \chi = 9 - 27 + 18 = 0 \quad\Rightarrow\quad g = \frac{2-0}{2} = 1 \;\checkmark $$

χ is invariant under re-triangulation, so a dense torus gives the same answer. Verified on this machine:

```python
import trimesh
t = trimesh.creation.torus(major_radius=1.0, minor_radius=0.3)
t.merge_vertices(merge_tex=True, merge_norm=True)
V, E, F = len(t.vertices), len(t.edges_unique), len(t.faces)
chi = V - E + F
print(V, E, F, chi, (2 - chi) / 2)
# → 1024 3072 2048 0 1.0     — 113× more triangles, identical χ and genus
```

**(c) Two disjoint spheres — where the code's formula is a proxy, not the truth**

`χ = 2 + 2 = 4`. The single-shell formula gives:

$$ g_{\text{code}} = \frac{2 - 4}{2} = -1 $$

The true total genus is `0`. The correct multi-component form `g = C − χ/2 = 2 − 2 = 0` recovers it. **Negative genus in the logs therefore means "more than one closed component", not "negative holes".**

### 2.5 Important caveat: genus as a defect index

In this project the reported genus is best read as a **topological defect index**, not a certified handle count, because:

1. **Open surfaces inflate it.** With `b` boundary loops, `χ = 2 − 2g − b`, so the code's `(2−χ)/2` returns `g + b/2`. Every unclosed hole adds `½`.
2. **Multiple components shift it** by `C − 1` (see 2.4c).
3. **Non-manifold edges** (shared by 3+ faces) break the surface assumption entirely.

This is exactly what the benchmark shows. For the corrupted sofa in [gt_recovery.csv](reports/eval/gt_recovery.csv):

| Stage | components | genus | watertight |
|---|---|---|---|
| corrupted | 8 | **8699.0** | 0 |
| repair_surface | 2 | 110.5 | 0 |
| repair_voxel | 1 | **0.0** | 1 |

A genus of 8699 is not 8699 donut holes — it is thousands of open boundary loops and non-manifold junctions being counted through the closed-surface formula. That is *useful*: it is a single scalar that collapses to exactly `0.0` when, and only when, the surface becomes a clean closed shell. The monotone drop `8699 → 110.5 → 0.0` is the metric doing its job.

---

## 3. Watertightness

### 3.1 In simple English

A mesh is **watertight** if you could fill it with water and none would leak out. There are no gaps, no missing triangles, no open edges. Equivalently: the surface cleanly separates "inside" from "outside", so the object has a well-defined volume.

Watertight is a **boolean**, and it is the strictest of the three topological checks — a mesh can have `C = 1` and `g = 0` and still leak.

### 3.2 Mathematical definition

For each unique edge `e ∈ E`, define its **face incidence count**:

$$ \deg_F(e) = \bigl|\{\, f \in F : e \subset f \,\}\bigr| $$

Then:

$$ \boxed{\text{watertight}(M) \iff \deg_F(e) = 2 \quad \forall\, e \in E} $$

Every edge must be shared by **exactly two** triangles. The three failure modes:

| `deg_F(e)` | Name | Meaning |
|---|---|---|
| `1` | **boundary edge** | a hole — the surface just stops here |
| `2` | **manifold edge** | correct |
| `≥ 3` | **non-manifold edge** | three or more sheets meet along one edge — impossible for a real surface |

A closely related but **separate** property is **winding consistency (orientability)**. If face `f₁` traverses edge `{i,j}` as `(i → j)`, its neighbour `f₂` must traverse it as `(j → i)`. When every shared edge is traversed in opposite directions, all normals point consistently outward:

$$ \text{winding\_consistent}(M) \iff \forall\, e \text{ shared by } f_1, f_2 : \; \vec{e}_{f_1} = -\vec{e}_{f_2} $$

**Watertight + orientable ⟹ the mesh bounds a solid**, and the signed volume via the divergence theorem is meaningful:

$$ \text{Vol}(M) = \frac{1}{6}\sum_{(a,b,c) \in F} \bigl(\mathbf{v}_a \times \mathbf{v}_b\bigr) \cdot \mathbf{v}_c $$

If this comes out negative, the winding is inverted (all normals point inward) — which is how [repair.py](../src/refinement/repair.py) re-orients faces after volumetric rebuild.

### 3.3 How the code measures it

[repair.py:634](../src/refinement/repair.py#L634):

```python
try:
    report.watertight_after = bool(repaired.is_watertight)
except Exception:
    report.watertight_after = False
```

Trimesh implements this by sorting each edge's index pair, grouping identical rows, and keeping only groups of size exactly 2:

```python
# trimesh/graph.py — is_watertight()
edges_sorted = np.sort(edges, axis=1)                       # {i,j} canonical form
groups = grouping.group_rows(edges_sorted, require_count=2) # keep only doubled edges
watertight = bool((len(groups) * 2) == len(edges))          # were ALL edges doubled?

opposing = edges[groups].reshape((-1, 4))[:, 1:3].T
winding  = bool(np.equal(*opposing).all())                  # opposite traversal check
```

The identity `len(groups) * 2 == len(edges)` is the whole test: if even one edge appeared once (a hole) or three times (non-manifold), it was discarded from `groups` and the counts no longer balance. Cost: `O(n_f log n_f)`, dominated by the sort.

### 3.4 Worked example

**(a) Closed cube — watertight**

12 triangles, 18 unique edges, `3 × 12 = 36` directed edges. Every unique edge is used by exactly 2 faces: `18 × 2 = 36` ✓.

**(b) Open box (lid removed) — not watertight**

Remove the top 2 triangles. The 4 edges of the top square are now used by 1 face each:

$$ \deg_F(e_{\text{top}}) = 1 \ne 2 \quad\Rightarrow\quad \text{watertight} = \texttt{False} $$

```python
import trimesh, numpy as np
cube = trimesh.creation.box()
print(cube.is_watertight)                         # True

open_box = cube.copy()
keep = np.ones(len(open_box.faces), dtype=bool)
keep[:2] = False                                  # delete two triangles
open_box.update_faces(keep)
print(open_box.is_watertight)                     # False
print(len(open_box.facets_boundary))              # 4 — the exposed boundary edges
```

**(c) Why watertightness is the hardest to earn**

Watertightness is the acceptance criterion for the whole repair stage, because it is the only one of the three that cannot be faked. In the benchmark, surface-local repair (hole filling + floater removal) reaches `C = 2, g = 110.5` but **still `watertight = 0`** — `fill_holes` only triangulates *boundary loops*, so it cannot close a defect that has no clean loop. Only the volumetric path (voxelise → SDF → marching cubes) produces `watertight = 1`, because marching cubes emits a closed iso-surface by construction.

---

## 4. Chamfer Distance (`CD`)

### 4.1 In simple English

Chamfer Distance answers: *"on average, how far is each point on surface A from the nearest point on surface B — and vice versa?"*

Think of it as sprinkling thousands of grains of sand evenly over each surface. For every grain on A, measure the distance to the closest grain on B, and average. Then do the same starting from B. Add the two averages. `CD = 0` means the surfaces coincide.

**Why both directions?** A one-directional distance can be fooled. If A is a small blob sitting entirely on top of a large surface B, every A-point is close to B (forward distance ≈ 0), even though B has huge regions nothing on A covers. The backward term catches that. Formally: the forward term penalises **inaccuracy** (points on A that shouldn't be there), the backward term penalises **incompleteness** (parts of B that A failed to reproduce).

### 4.2 Mathematical definition

Let `P = {p₁,…,p_N} ⊂ ℝ³` be points sampled from mesh A, and `Q = {q₁,…,q_M} ⊂ ℝ³` from mesh B. The **symmetric, mean-form Chamfer Distance** used here is:

$$ \boxed{\;\mathrm{CD}(P,Q) \;=\; \underbrace{\frac{1}{N}\sum_{p \in P} \min_{q \in Q} \lVert p - q \rVert_2}_{\text{forward, } \mathrm{CD}_{A \to B}} \;+\; \underbrace{\frac{1}{M}\sum_{q \in Q} \min_{p \in P} \lVert q - p \rVert_2}_{\text{backward, } \mathrm{CD}_{B \to A}}\;} $$

with the Euclidean norm

$$ \lVert p - q \rVert_2 = \sqrt{(p_x - q_x)^2 + (p_y - q_y)^2 + (p_z - q_z)^2}. $$

**Properties.**

- Symmetric: `CD(P,Q) = CD(Q,P)`.
- Non-negative, and `= 0` iff the point sets coincide.
- **Not a true metric** — the triangle inequality can fail.
- Units are *length* (same units as the mesh). This is why normalisation matters (§4.5).

**Variant note.** Some papers use squared distances `‖·‖²` and/or a `½` factor. This project uses **unsquared L2 with no ½ factor** ([geometry_metrics.py:55-63](../src/geometry_metrics.py#L55-L63)), which keeps the value in the same units as the model and makes it directly readable as "average surface error". When comparing to published numbers, always check which convention they used — the squared form yields numerically much smaller values.

**Related metric — Hausdorff.** Swap the mean for a max and you get the Hausdorff distance, the *worst-case* deviation:

$$ \mathrm{HD}(P,Q) = \max\Bigl\{ \max_{p\in P}\min_{q\in Q}\lVert p-q\rVert,\;\; \max_{q\in Q}\min_{p\in P}\lVert q-p\rVert \Bigr\} $$

The pipeline also reports **HD95**, the 95th percentile of the pooled distance set, which is the same idea with outlier robustness.

### 4.3 How the code measures it

Three steps: sample → build KD-tree → query.

**Step 1 — area-weighted surface sampling** ([geometry_metrics.py:35-41](../src/geometry_metrics.py#L35-L41)):

```python
def _sample_surface(mesh, n_points=10_000):
    pts, face_ids = trimesh.sample.sample_surface(mesh, n_points)
    normals = mesh.face_normals[face_ids]
    return pts.astype(np.float64), normals.astype(np.float64)
```

Faces are drawn with probability proportional to their area, `P(f) = area(f)/Σ area`, then a uniform point is drawn inside the chosen triangle via barycentric coordinates:

$$ p = (1-\sqrt{r_1})\,\mathbf{a} + \sqrt{r_1}(1-r_2)\,\mathbf{b} + \sqrt{r_1}\,r_2\,\mathbf{c}, \qquad r_1, r_2 \sim \mathcal{U}(0,1) $$

The `√r₁` (rather than `r₁`) is what makes the distribution uniform over *area* instead of clustering at vertex `a`. Area weighting matters: without it, a densely tessellated region would dominate the sample and a large flat face would be under-represented.

**Step 2 — nearest neighbours via KD-tree** ([geometry_metrics.py:44-48](../src/geometry_metrics.py#L44-L48)):

```python
def _nearest_distances(src, tgt):
    from scipy.spatial import cKDTree
    tree = cKDTree(tgt)
    dists, _ = tree.query(src, k=1)
    return dists.astype(np.float64)
```

Brute force is `O(N·M)` — 64 million distance evaluations at `N = M = 8000`. The KD-tree recursively splits space by alternating axes, giving `O(M log M)` build and `O(N log M)` query — roughly a 500× speed-up at these sizes, with **exact** (not approximate) results.

**Step 3 — combine** ([geometry_metrics.py:55-63](../src/geometry_metrics.py#L55-L63)):

```python
def chamfer_distance(mesh_a, mesh_b, n_points=8_000):
    """Bidirectional Chamfer Distance: CD = mean(A→B) + mean(B→A)."""
    pts_a, _ = _sample_surface(mesh_a, n_points)
    pts_b, _ = _sample_surface(mesh_b, n_points)
    d_ab = _nearest_distances(pts_a, pts_b)
    d_ba = _nearest_distances(pts_b, pts_a)
    cd_fwd, cd_bwd = float(np.mean(d_ab)), float(np.mean(d_ba))
    return {"cd": cd_fwd + cd_bwd, "cd_forward": cd_fwd, "cd_backward": cd_bwd}
```

Forward and backward are returned separately, so a diagnosis is possible: `cd_forward ≫ cd_backward` means spurious added geometry; the reverse means missing geometry.

### 4.4 Worked example (computed by hand)

Take tiny point sets so every number is checkable.

$$ P = \{(0,0,0),\; (1,0,0)\}, \qquad Q = \{(0,0,0.1),\; (1,0,-0.1),\; (0.5,0,0)\} $$

**Forward, `P → Q`:**

| `p` | dist to `q₁` | dist to `q₂` | dist to `q₃` | **min** |
|---|---|---|---|---|
| `(0,0,0)` | `0.100` | `√(1+0.01)=1.005` | `0.500` | **0.100** |
| `(1,0,0)` | `1.005` | `0.100` | `0.500` | **0.100** |

$$ \mathrm{CD}_{P\to Q} = \frac{0.100 + 0.100}{2} = 0.1000 $$

**Backward, `Q → P`:**

| `q` | dist to `p₁` | dist to `p₂` | **min** |
|---|---|---|---|
| `(0,0,0.1)` | `0.100` | `1.005` | **0.100** |
| `(1,0,-0.1)` | `1.005` | `0.100` | **0.100** |
| `(0.5,0,0)` | `0.500` | `0.500` | **0.500** |

$$ \mathrm{CD}_{Q\to P} = \frac{0.100 + 0.100 + 0.500}{3} = 0.2333 $$

**Total:**

$$ \mathrm{CD} = 0.1000 + 0.2333 = \mathbf{0.3333} $$

Note how the asymmetry is informative: the forward term is a clean `0.1`, but `q₃ = (0.5,0,0)` — a bump present in Q and absent from P — is caught **only** by the backward term. A one-sided Chamfer would have reported `0.1` and declared the surfaces near-identical.

Verify:

```python
import numpy as np
from scipy.spatial import cKDTree

P = np.array([[0,0,0], [1,0,0]], dtype=float)
Q = np.array([[0,0,0.1], [1,0,-0.1], [0.5,0,0]], dtype=float)

d_pq, _ = cKDTree(Q).query(P, k=1)
d_qp, _ = cKDTree(P).query(Q, k=1)
print(d_pq.mean(), d_qp.mean(), d_pq.mean() + d_qp.mean())
# 0.1  0.23333333333333334  0.33333333333333337
```

### 4.5 Normalisation — why raw CD is meaningless across objects

CD carries units. A ModelNet chair may be 3 units tall and a ModelNet table 300 — the same *relative* error would give CD values 100× apart. So every mesh is mapped into a unit box before comparison ([gt_recovery_benchmark.py:60-83](../scripts/gt_recovery_benchmark.py#L60-L83)):

$$ \mathbf{v}' = \frac{\mathbf{v} - \mathbf{c}}{s}, \qquad \mathbf{c} = \text{centroid}(M), \quad s = \max\bigl(\text{extent}_x, \text{extent}_y, \text{extent}_z\bigr) $$

```python
m.apply_translation(-m.centroid)
scale = float(np.max(m.extents))
if scale > 1e-9:
    m.apply_scale(1.0 / scale)
```

After this, **CD is read as a fraction of the object's longest dimension**. `CD = 0.035` means the average surface deviation is 3.5% of the object's size. This is the only form in which CD is comparable across objects, and it is the form reported in [gt_recovery.csv](reports/eval/gt_recovery.csv).

Note this normalisation removes *scale* confounds only. Rigid pose is handled by construction in that benchmark — the corrupted mesh is derived from the GT, so the two are already aligned and no ICP step is needed. If you ever compare independently generated meshes, you must align them first (ICP) or CD will measure pose error, not shape error.

### 4.6 Statistical properties

CD as computed here is a **Monte-Carlo estimator**, since the points are randomly sampled. Writing `dᵢ = min_q ‖pᵢ − q‖`, the forward term is a sample mean:

$$ \widehat{\mathrm{CD}}_{A\to B} = \frac{1}{N}\sum_{i=1}^{N} d_i, \qquad \mathbb{E}\bigl[\widehat{\mathrm{CD}}_{A\to B}\bigr] = \mathrm{CD}_{A\to B} $$

It is unbiased, and by the CLT its standard error is

$$ \mathrm{SE} = \frac{\sigma_d}{\sqrt{N}}, \qquad \sigma_d^2 = \frac{1}{N-1}\sum_i (d_i - \bar{d})^2 $$

with 95% CI `d̄ ± 1.96·SE`. At `N = 8000` the sampling noise is typically well below the effect sizes being measured (~10⁻³ of the object size), but two consequences follow:

1. **CD is not deterministic** unless the RNG is seeded. Repeated runs on identical meshes differ in the 4th–5th decimal.
2. **Never report differences smaller than the SE** as an improvement. To compare two repair conditions rigorously, run `k` seeds per condition and use a paired t-test or Wilcoxon signed-rank across the mesh set, not a single-run delta.

By contrast, components / genus / watertightness are **exact and deterministic** — they are integer counts over the mesh's combinatorics, with no sampling involved. This is a good reason to lead with the topological metrics and use CD as the geometric corroborator.

---

## 5. How the Four Metrics Work Together

### 5.1 They are complementary, not redundant

Each catches a failure the others miss:

| Defect | `C` | `g` | watertight | `CD` |
|---|---|---|---|---|
| Floating debris beside the object | **catches** | — | — | catches (backward) |
| Tunnel bored through a cushion | — | **catches** | — | catches (weakly) |
| Missing triangle / crack | — | inflates | **catches** | catches (weakly) |
| Surface bulges in the wrong place | — | — | — | **catches** |
| Whole object is the wrong shape | — | — | — | **catches** |

The topological trio detects *structural impossibility* — geometry that could not exist as a physical object. Chamfer detects *dimensional inaccuracy* — geometry that is possible but wrong. **A mesh can be perfectly topologically clean and still be the wrong object**, which is precisely why CD against a ground truth is required to prove the repair does not simply destroy the shape.

### 5.2 Composition into the hallucination score

[discriminator.py:295-362](../src/discriminator.py#L295-L362) folds the intrinsic metrics into a single value in `[0,1]`. Each raw metric is first mapped to a normalised penalty:

$$ \pi_{\text{comp}} = \min\left(1,\; \frac{C - \tau_C}{5}\right), \qquad \pi_{\text{genus}} = \min\left(1,\; \frac{|g| - \tau_g}{10}\right) $$

with default thresholds `τ_C = 1` (one component is ideal) and `τ_g = 0` (no handles is ideal). These join the spectral and face-quality penalties in a weighted sum:

$$ S = 0.20\,\pi_{\text{comp}} + 0.30\,\pi_{\text{genus}} + 0.15\,\pi_{\text{var}} + 0.10\,\pi_{\text{fiedler}} + 0.10\,\pi_{\text{cot}} + 0.15\,\pi_{\text{quality}} $$

$$ S \leftarrow \operatorname{clip}(S, 0, 1) $$

Genus carries the single largest weight (0.30) because, as §2.5 showed, it is the metric that aggregates the widest range of structural defects into one monotone number.

### 5.3 Real measured values

From [docs/reports/eval/gt_recovery.csv](reports/eval/gt_recovery.csv), object `sofa/sofa_0681` (all errors measured against the watertight ground truth, in normalised units):

| Stage | `CD` ↓ | HD95 ↓ | NCS ↑ | `C` | `g` | watertight |
|---|---|---|---|---|---|---|
| corrupted | 0.0353 | 0.0548 | 0.742 | 8 | 8699.0 | 0 |
| repair_surface | **0.0318** | **0.0451** | 0.768 | 2 | 110.5 | 0 |
| repair_voxel | 0.0347 | 0.0601 | **0.876** | **1** | **0.0** | **1** |
| voxel_plain | 0.0339 | 0.0596 | 0.872 | 1 | 0.0 | 1 |

Read this carefully, because it is the central trade-off of the whole pipeline:

- **Surface repair wins on CD/HD95** (0.0318 vs 0.0347) — it touches the geometry minimally, so points stay close to where they were. But it **never becomes watertight**, and genus stays at 110.5.
- **Voxel repair wins on every topological metric** (`C = 1`, `g = 0`, watertight) **and on normal consistency** (0.876 vs 0.768), but pays ~9% higher CD because re-extracting through a voxel grid resamples the entire surface.

Neither is universally "better". The choice depends on whether downstream use requires a sealed solid (3D printing, physics simulation, volume computation → voxel) or maximal fidelity to the input surface (visual comparison, minimal-edit refinement → surface).

---

## 6. Reproducing All Four Metrics

Save as `scripts/explain_metrics_demo.py` and run with the project venv (`.venv\Scripts\python.exe`):

```python
"""Compute all four metrics on a pair of meshes."""
import sys
import numpy as np
import trimesh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def load_normalized(path):
    m = trimesh.load(path, process=True)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(list(m.geometry.values()))
    m = m.copy()
    m.merge_vertices(merge_tex=True, merge_norm=True)   # §0.1 — mandatory
    m.apply_translation(-m.centroid)
    s = float(np.max(m.extents))
    if s > 1e-9:
        m.apply_scale(1.0 / s)
    return m


def n_components(m):
    e, n = m.edges_unique, m.vertices.shape[0]
    if n == 0:
        return 0
    if len(e) == 0:
        return n
    A = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return int(connected_components(A, directed=False)[0])


def genus(m):
    V, E, F = m.vertices.shape[0], len(m.edges_unique), m.faces.shape[0]
    if V == 0:
        return 0.0
    return (2.0 - float(V - E + F)) / 2.0


def chamfer(a, b, n=8000, seed=0):
    np.random.seed(seed)                       # make it reproducible — §4.6
    pa, _ = trimesh.sample.sample_surface(a, n)
    pb, _ = trimesh.sample.sample_surface(b, n)
    d_ab, _ = cKDTree(pb).query(pa, k=1)
    d_ba, _ = cKDTree(pa).query(pb, k=1)
    fwd, bwd = float(d_ab.mean()), float(d_ba.mean())
    return fwd + bwd, fwd, bwd


def report(path, gt_path=None):
    m = load_normalized(path)
    V, E, F = m.vertices.shape[0], len(m.edges_unique), m.faces.shape[0]
    print(f"\n{path}")
    print(f"  V={V}  E={E}  F={F}")
    print(f"  Euler characteristic chi = V - E + F = {V - E + F}")
    print(f"  Connected components C   = {n_components(m)}        (ideal 1)")
    print(f"  Genus g = (2 - chi)/2    = {genus(m):.1f}      (ideal 0)")
    print(f"  Watertight               = {m.is_watertight}  (ideal True)")
    print(f"  Winding consistent       = {m.is_winding_consistent}")
    if gt_path:
        gt = load_normalized(gt_path)
        cd, fwd, bwd = chamfer(m, gt)
        print(f"  Chamfer to GT            = {cd:.6f}  "
              f"[fwd {fwd:.6f}, bwd {bwd:.6f}]   (ideal 0)")


if __name__ == "__main__":
    report(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
```

Usage:

```powershell
.venv\Scripts\python.exe scripts\explain_metrics_demo.py "3d_samples\sofa_generated_raw.obj" "3d_samples\sofa_generated_volumetric_repair.obj"
```

---

## 7. Quick Reference

| Metric | Symbol | Formula | Complexity | Range | Ideal | Deterministic? |
|---|---|---|---|---|---|---|
| Connected components | `C`, `b₀` | `\|V/~\|` = `dim ker(L)` | `O(n_v + n_e)` | `[1, n_v]` | `1` | yes |
| Euler characteristic | `χ` | `n_v − n_e + n_f` | `O(n_f)` | `ℤ` | `2` per shell | yes |
| Genus | `g` | `(2 − χ)/2` | `O(n_f)` | `ℝ` (proxy) | `0` | yes |
| Watertightness | — | `∀e: deg_F(e) = 2` | `O(n_f log n_f)` | `{T, F}` | `True` | yes |
| Chamfer distance | `CD` | `mean‖A→B‖ + mean‖B→A‖` | `O(N log M)` | `[0, ∞)` | `0` | no (sampled) |

**Three rules to remember**

1. **Weld first.** `merge_vertices(merge_tex=True, merge_norm=True)` before any topological metric, or the numbers are fiction.
2. **Use unique edges.** `edges_unique`, never `edges`, in χ.
3. **Normalise before Chamfer.** Otherwise you are measuring object size, not object error.

---

### Further reading

- Euler–Poincaré formula and surface classification — Armstrong, *Basic Topology*, Ch. 7.
- Chamfer Distance for 3D reconstruction — Fan, Su & Guibas, *A Point Set Generation Network for 3D Object Reconstruction from a Single Image*, CVPR 2017.
- Mesh repair taxonomy (holes, non-manifold edges, self-intersections) — Attene, Campen & Kobbelt, *Polygon Mesh Repairing: An Application Perspective*, ACM Computing Surveys 2013.
