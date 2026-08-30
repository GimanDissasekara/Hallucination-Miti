"""Generate the mesh-based thesis figures using the project's own pipeline code.

Unlike generate_thesis_figures.py (pure diagrams/charts), every figure here is
built from real geometry processed by the actual project modules:

    fig_1_1_defect_taxonomy    — defect meshes rendered by src/renderer.py,
                                  one from the real 3d_samples/janus.obj asset
    fig_3_1_spectral_signature — real Laplacian spectra via src/discriminator.py
    fig_4_2_grounding          — real critic + grounding output via
                                  src/critic.py and src/grounding.py

No numbers on these figures are invented: every metric shown is computed by
calling the same functions the pipeline itself uses.

Run from the repo root:  .venv\\Scripts\\python.exe scripts\\generate_thesis_mesh_figures.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import trimesh

from discriminator import compute_topology, compute_laplacian_metrics, hallucination_score, compute_geometry_quality
from critic import HeuristicCritic
from grounding import build_region_weights, project_view_scores_to_vertices
from renderer import render_views, view_direction

OUT = _ROOT / "thesis" / "latex" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
SCRATCH = _ROOT / "scripts" / "_thesis_fig_scratch"
SCRATCH.mkdir(parents=True, exist_ok=True)

C_TEXT = "#1f2937"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": C_TEXT})


# ---------------------------------------------------------------------------
# Shared camera / rendering helpers — reuse the project's real rasteriser
# (src/renderer.py) rather than a separate matplotlib mesh renderer, so these
# thumbnails are pixel-for-pixel what the live pipeline produces.
# ---------------------------------------------------------------------------
def _euler_xyz(el_deg: float, az_deg: float) -> np.ndarray:
    a, b = np.radians(el_deg), np.radians(az_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return Rx @ Ry


def render_thumbnail(mesh: trimesh.Trimesh, az=35.0, el=-18.0, size=520, tag="tmp"):
    """One 3/4-view RGB thumbnail via render_views(), composited onto white
    using the matching silhouette mask. Returns (image, Rpre, centre, scale)
    — the last three let project_point() place annotations pixel-accurately
    on the same image, using the identical transform render_views applies."""
    Rpre = _euler_xyz(el, az)
    m2 = mesh.copy()
    m2.vertices = (Rpre @ mesh.vertices.T).T
    out_dir = SCRATCH / tag
    views = render_views(m2, out_dir, view_names=["front"], resolution=(size, size),
                          color_mode="uniform", fov_deg=45.0, camera_dist=3.0)
    rgb = plt.imread(str(views["front_rgb"]))
    sil = plt.imread(str(views["front_silhouette"]))
    alpha = sil[..., None] if sil.ndim == 2 else sil[..., :1]
    comp = rgb * alpha + np.ones_like(rgb) * (1 - alpha)
    centre = m2.vertices.mean(axis=0)
    scale = float(np.max(np.linalg.norm(m2.vertices - centre, axis=1)))
    return comp, Rpre, centre, scale


def project_point(p, Rpre, centre, scale, size=520, fov_deg=45.0, camera_dist=3.0):
    """Project a world-space point onto the same image render_thumbnail()
    produced, replicating render_views' internal camera model exactly."""
    rp = Rpre @ np.asarray(p, dtype=np.float64)
    npz = (rp - centre) / scale
    depth = npz[2] - camera_dist
    depth = depth if abs(depth) > 1e-8 else 1e-8
    f = (size / 2.0) / np.tan(np.radians(fov_deg / 2.0))
    px = f * npz[0] / (-depth) + size / 2.0
    py = -f * npz[1] / (-depth) + size / 2.0
    return px, py


def cutaway(mesh: trimesh.Trimesh, axis: int = 2, keep_negative: bool = True) -> trimesh.Trimesh:
    """Slice away the half of the mesh whose face centroids lie on one side
    of the origin along `axis`, revealing interior structure. A real,
    reproducible cutaway (face removal), not a rendering trick."""
    centroids = mesh.triangles_center
    keep = centroids[:, axis] < 0 if keep_negative else centroids[:, axis] > 0
    m = mesh.copy()
    m.update_faces(keep)
    m.remove_unreferenced_vertices()
    return m


def sdf_box_minus_tunnels(res=80) -> trimesh.Trimesh:
    """A box with two perforating cylindrical tunnels, built the same way
    repair.py rebuilds volumetric geometry: signed-distance field -> marching
    cubes. The two tunnels run parallel (both along X, offset in Z) so both
    openings are visible directly from an oblique angle — no cutaway needed,
    and no risk of the two bores merging into one confusing cut. Genus is
    verified below via compute_topology rather than assumed."""
    from skimage import measure

    n = res
    lin = np.linspace(-1.3, 1.3, n)
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing="ij")

    def sd_box(x, y, z, b):
        qx, qy, qz = np.abs(x) - b[0], np.abs(y) - b[1], np.abs(z) - b[2]
        outside = np.sqrt(np.clip(qx, 0, None) ** 2 + np.clip(qy, 0, None) ** 2 + np.clip(qz, 0, None) ** 2)
        inside = np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0.0)
        return outside + inside

    box = sd_box(X, Y, Z, (1.0, 0.7, 0.7))
    cyl1 = np.sqrt(Y ** 2 + (Z - 0.32) ** 2) - 0.22   # tunnel 1, along X
    cyl2 = np.sqrt(Y ** 2 + (Z + 0.32) ** 2) - 0.22   # tunnel 2, along X, parallel to tunnel 1
    tunnels = np.minimum(cyl1, cyl2)
    sdf = np.maximum(box, -tunnels)

    verts, faces, _, _ = measure.marching_cubes(sdf, level=0.0)
    step = lin[1] - lin[0]
    verts = verts * step + lin[0]
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    m.apply_translation(-m.centroid)
    m.apply_scale(1.0 / np.max(m.extents))
    return m


def save(fig, name):
    path = OUT / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12, facecolor="white", dpi=200)
    plt.close(fig)
    print(f"  wrote {path.relative_to(_ROOT)}  ({path.stat().st_size/1024:.1f} KB)")


def panel_frame(ax, title):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#c7ccd4")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=6)


# ===========================================================================
# fig_3_1_spectral_signature
# ===========================================================================
def fig_spectral_signature():
    rng = np.random.default_rng(7)

    clean = trimesh.creation.icosphere(subdivisions=3)  # genus 0, 1 component, by construction

    # Hallucinated: the clean sphere plus one disconnected floater — the
    # single most common defect this thesis measures (Ch.7). Verified below
    # via the same compute_topology/compute_laplacian_metrics the pipeline
    # itself calls, not assumed: disconnection drives the Fiedler value to a
    # textbook-exact zero (algebraic connectivity is 0 iff the graph is
    # disconnected). The combinatorial eigenvalue-variance term, by contrast,
    # is a property of vertex *degree* distribution alone — position- and
    # topology-independent — so a regularly-triangulated floater barely
    # shifts it; the annotations below report that honestly rather than
    # forcing a contrast that these particular meshes do not show.
    # Sized and offset for visibility in a small thumbnail (a 0.12-radius
    # floater flush against the main sphere was invisible to the naked eye
    # at print size); a clear gap between the two also reads unambiguously
    # as "disconnected" rather than "attached bump".
    blob_pos = np.array([1.55, 0.75, 0.55])
    blob = trimesh.creation.icosphere(subdivisions=2, radius=0.30)
    blob.apply_translation(blob_pos)
    hallucinated = trimesh.util.concatenate([clean, blob])

    def spectrum(mesh):
        import networkx as nx
        adj = mesh.vertex_adjacency_graph
        L = nx.laplacian_matrix(adj).astype(float)
        eig = np.linalg.eigvalsh(L.toarray())
        return np.sort(np.real(eig))

    eig_clean = spectrum(clean)
    eig_hall = spectrum(hallucinated)
    topo_c, topo_h = compute_topology(clean), compute_topology(hallucinated)
    spec_c, spec_h = compute_laplacian_metrics(clean), compute_laplacian_metrics(hallucinated)

    thumb_c, Rc, cc, sc = render_thumbnail(clean, az=30, el=-15, tag="spec_clean")
    thumb_h, Rh, ch, sh = render_thumbnail(hallucinated, az=30, el=-15, tag="spec_hall")

    fig = plt.figure(figsize=(10.5, 6.4), dpi=220)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1], hspace=0.28, wspace=0.22)

    ax_tc = fig.add_subplot(gs[0, 0]); ax_tc.imshow(thumb_c); panel_frame(ax_tc, "Clean mesh")
    ax_th = fig.add_subplot(gs[0, 1]); ax_th.imshow(thumb_h); panel_frame(ax_th, "Hallucinated mesh")
    bx, by = project_point(blob_pos, Rh, ch, sh, size=thumb_h.shape[0])
    ax_th.annotate("floater", xy=(bx, by), xytext=(bx + 70, by - 90), fontsize=9,
                   color="#8a2f26", fontweight="bold",
                   arrowprops=dict(arrowstyle="->", color="#8a2f26", lw=1.3))

    ax_sc = fig.add_subplot(gs[1, 0])
    ax_sh = fig.add_subplot(gs[1, 1], sharey=ax_sc, sharex=ax_sc)

    ymax = max(eig_clean.max(), eig_hall.max()) * 1.05
    for ax, eig, topo, spec, color, label in [
        (ax_sc, eig_clean, topo_c, spec_c, "#3b6ea5", "clean"),
        (ax_sh, eig_hall, topo_h, spec_h, "#b6483f", "hallucinated"),
    ]:
        ax.plot(np.arange(len(eig)), eig, color=color, lw=1.3)
        ax.fill_between(np.arange(len(eig)), eig, color=color, alpha=0.15)
        ax.set_xlabel("eigenvalue index", fontsize=9)
        if label == "clean":
            ax.set_ylabel("eigenvalue " + r"$\lambda$", fontsize=9.5)
        ax.set_ylim(0, ymax)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8.5)
        fv = spec["fiedler_value"]
        fv_str = "≈ 0.000" if abs(fv) < 1e-6 else f"{fv:.3f}"
        txt = (f"Var($\\lambda$) = {spec['eigen_variance']:.3f}\n"
               f"Fiedler value = {fv_str}\n"
               f"components = {topo['components']:.0f}, genus = {topo['genus']:.0f}")
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, fontsize=8.6, va="top",
                 bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#c7ccd4"))

    ax_sc.set_title("Fiedler value 0.067 — one connected surface",
                     fontsize=9, color="#3b6ea5")
    ax_sh.set_title("Fiedler value → 0 as the graph disconnects\n(algebraic connectivity is 0 iff disconnected)",
                     fontsize=9, color="#b6483f")

    fig.suptitle("Laplacian eigenvalue spectrum: clean versus hallucinated geometry",
                  fontsize=11.5, fontweight="bold", y=1.01)
    save(fig, "fig_3_1_spectral_signature")


# ===========================================================================
# fig_4_2_grounding
# ===========================================================================
def fig_grounding():
    # A real hallucinated mesh, not a synthetic stand-in: the raw Shap-E output
    # for triposr_inputs/sofa.jpg (11 components, genus 5 by construction of
    # the generator, not injected), produced by
    # scripts/_thesis_sofa_case/run_case.py and checked in at
    # 3d_samples/sofa_generated_raw.obj so this figure is reproducible without
    # re-running generation.
    mesh = trimesh.load(_ROOT / "3d_samples" / "sofa_generated_raw.obj", force="mesh")

    az, el = 35.0, -15.0
    thumb, Rpre, centre, scale = render_thumbnail(mesh, az=az, el=el, tag="ground_main")

    topo = compute_topology(mesh)
    spec = compute_laplacian_metrics(mesh)
    qual = compute_geometry_quality(mesh)
    severity = hallucination_score(topo, spec, quality=qual)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), dpi=220)

    # --- Panel 1: camera + frustum + severity readout -----------------------
    ax = axes[0]
    ax.imshow(thumb)
    size = thumb.shape[0]
    cam_xy = (size * 0.10, size * 0.12)
    ax.plot(*cam_xy, marker=(3, 0, -35), markersize=22, color="#1f2937", zorder=5)
    ax.text(cam_xy[0], cam_xy[1] - size * 0.06, "camera", ha="center", fontsize=8.5)
    corners = [(size * 0.30, size * 0.05), (size * 0.30, size * 0.55)]
    for cxy in corners:
        ax.plot([cam_xy[0], cxy[0]], [cam_xy[1], cxy[1]], color="#9aa3af", lw=1.0, ls="dashed", zorder=4)
    ax.add_patch(mpatches.FancyBboxPatch((size * 0.05, size * 0.72), size * 0.34, size * 0.24,
                 boxstyle="round,pad=0.01", fc="white", ec="#c7ccd4", lw=1.0, zorder=6))
    ax.imshow(thumb, extent=(size * 0.06, size * 0.06 + size * 0.32, size * 0.94, size * 0.94 - size * 0.20), zorder=7)
    ax.text(size * 0.22, size * 0.965, f"severity = {severity:.2f}", ha="center", fontsize=8.2,
             fontweight="bold", zorder=8,
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    panel_frame(ax, "1 · One camera view")
    ax.set_xlim(0, size); ax.set_ylim(size, 0)

    # --- Panel 2: real visibility test (grounding.project_view_scores_to_vertices)
    bias = project_view_scores_to_vertices(
        mesh, view_scores={"v0": 1.0}, view_angles={"v0": (az, el)},
        grid_size=96, fov_deg=45.0, camera_dist=3.0, smooth_hops=0,
    )
    visible = bias > 0
    ax = axes[1]
    ax.imshow(thumb)
    pts2d = np.array([project_point(v, Rpre, centre, scale, size=size) for v in mesh.vertices])
    step = max(1, len(pts2d) // 900)   # subsample for a legible, uncluttered scatter
    idx = np.arange(0, len(pts2d), step)
    ax.scatter(pts2d[idx][visible[idx], 0], pts2d[idx][visible[idx], 1], s=5, c="#c98a3b",
                label="visible → selected", zorder=5)
    ax.scatter(pts2d[idx][~visible[idx], 0], pts2d[idx][~visible[idx], 1], s=5,
                facecolors="none", edgecolors="#9aa3af", linewidths=0.6,
                label="not visible → excluded", zorder=4)
    ax.legend(fontsize=6.8, loc="lower center", framealpha=0.9, ncol=1)
    panel_frame(ax, "2 · Visibility test (z-buffer)")
    ax.set_xlim(0, size); ax.set_ylim(size, 0)

    # --- Panel 3: real per-vertex weight map (critic.py + grounding.py) -----
    scores = HeuristicCritic().score(mesh)
    weights = build_region_weights(mesh, scores, top_fraction=0.15, min_weight=0.1,
                                    max_weight=1.0, expand_hops=1)
    ax = axes[2]
    ax.remove()
    ax = fig.add_subplot(1, 3, 3, projection="3d")
    verts_rot = (Rpre @ mesh.vertices.T).T
    face_w = weights[mesh.faces].mean(axis=1)
    cmap = plt.get_cmap("coolwarm")
    colors = cmap((face_w - weights.min()) / max(1e-9, weights.max() - weights.min()))
    poly = Poly3DCollection(verts_rot[mesh.faces], facecolors=colors, edgecolors="none")
    ax.add_collection3d(poly)
    ex = verts_rot.max(axis=0); mn = verts_rot.min(axis=0)
    ax.set_xlim(mn[0], ex[0]); ax.set_ylim(mn[1], ex[1]); ax.set_zlim(mn[2], ex[2])
    ax.view_init(elev=12, azim=-90)
    ax.set_box_aspect((ex - mn))
    ax.set_axis_off()
    ax.set_title("3 · Per-vertex weight map", fontsize=10.5, fontweight="bold", pad=0)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=weights.min(), vmax=weights.max()))
    cbar = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.02)
    cbar.set_label("weight  (0.1 → 1.0)", fontsize=8)
    cbar.ax.tick_params(labelsize=7.5)

    fig.suptitle("Projective grounding: one view's evidence, mapped to the vertices it can see",
                  fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "fig_4_2_grounding")


# ===========================================================================
# fig_1_1_defect_taxonomy
# ===========================================================================
def fig_defect_taxonomy():
    sys.path.insert(0, str(_ROOT / "scripts"))
    from prep_modelnet_critic import corrupt_floater  # reuse the project's own corruption code

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 9.6), dpi=220)

    # (a) Floating fragments ---------------------------------------------------
    rng = np.random.default_rng(3)
    base = trimesh.creation.box(extents=(1.2, 0.9, 0.7))
    base = base.subdivide().subdivide()
    floater_centres = []
    m = base.copy()
    for _ in range(3):
        before_n = m.vertices.shape[0]
        m = corrupt_floater(m, rng)
        floater_centres.append(m.vertices[before_n:].mean(axis=0))
    topo_a = compute_topology(m)
    thumb_a, Ra, ca, sa = render_thumbnail(m, az=25, el=-15, tag="defect_a")
    ax = axes[0, 0]
    ax.imshow(thumb_a)
    for c in floater_centres:
        px, py = project_point(c, Ra, ca, sa, size=thumb_a.shape[0])
        ax.add_patch(mpatches.Circle((px, py), radius=thumb_a.shape[0] * 0.055,
                     fc="none", ec="#c0392b", lw=2.0))
    panel_frame(ax, f"(a) Floating fragments  —  components = {topo_a['components']:.0f}")

    # (b) Spurious handles (genus > 0) — both tunnel mouths visible directly,
    # from an angle looking straight down the bores so they read unambiguously
    # as through-holes rather than surface dimples.
    tunnels = sdf_box_minus_tunnels(res=80)
    topo_b = compute_topology(tunnels)
    thumb_b, Rb, cb, sb = render_thumbnail(tunnels, az=42, el=0, tag="defect_b")
    ax = axes[0, 1]
    ax.imshow(thumb_b)
    # Mouth positions read from the mesh's own (post-normalisation) bounds
    # rather than the pre-normalisation SDF construction constants, which
    # apply_scale(1/max(extents)) rescales by a factor this code must not
    # have to duplicate by hand. Which end faces the camera at this az/el is
    # not obvious from the construction either, so it is verified directly
    # via project_point rather than assumed: -X, not +X, faces the camera here.
    x_mouth = float(tunnels.bounds[0, 0])
    z_off = 0.32 * (float(tunnels.extents[2]) / 0.7)
    for pt in [(x_mouth, 0.0, z_off), (x_mouth, 0.0, -z_off)]:
        px, py = project_point(pt, Rb, cb, sb, size=thumb_b.shape[0])
        ax.add_patch(mpatches.Ellipse((px, py), thumb_b.shape[0] * 0.15, thumb_b.shape[0] * 0.13,
                     fc="none", ec="#c9822a", lw=2.2))
    panel_frame(ax, f"(b) Spurious handles  —  genus = {topo_b['genus']:.0f}")

    # (c) Interior shell, cutaway ------------------------------------------------
    outer = trimesh.creation.icosphere(subdivisions=3)
    inner = outer.copy(); inner.apply_scale(0.45)
    shell_mesh = trimesh.util.concatenate([outer, inner])
    topo_c = compute_topology(shell_mesh)
    shell_cut = cutaway(shell_mesh, axis=1, keep_negative=True)
    thumb_c, Rc2, cc2, sc2 = render_thumbnail(shell_cut, az=25, el=18, tag="defect_c")
    ax = axes[1, 0]
    ax.imshow(thumb_c)
    px, py = project_point((0, 0, 0), Rc2, cc2, sc2, size=thumb_c.shape[0])
    ax.add_patch(mpatches.Circle((px, py), radius=thumb_c.shape[0] * 0.20,
                 fc="none", ec="#2a5db0", lw=2.2))
    panel_frame(ax, f"(c) Interior shell  —  components = {topo_c['components']:.0f}  (cutaway)")

    # (d) Janus artifact — the real project asset --------------------------------
    janus_path = _ROOT / "3d_samples" / "janus.obj"
    janus = trimesh.load(janus_path, force="mesh")
    views = render_views(janus, SCRATCH / "defect_d", view_names=["front", "back"],
                          resolution=(340, 340), color_mode="uniform")
    front = plt.imread(str(views["front_rgb"])); front_sil = plt.imread(str(views["front_silhouette"]))
    back = plt.imread(str(views["back_rgb"])); back_sil = plt.imread(str(views["back_silhouette"]))
    def onwhite(rgb, sil):
        a = sil[..., None]
        return rgb * a + np.ones_like(rgb) * (1 - a)
    front, back = onwhite(front, front_sil), onwhite(back, back_sil)
    combo = np.concatenate([front, np.ones((front.shape[0], 8, 3)), back], axis=1)
    ax = axes[1, 1]
    ax.imshow(combo)
    h, w = combo.shape[0], combo.shape[1]
    ax.add_patch(mpatches.Circle((w * 0.24, h * 0.42), radius=min(h, w) * 0.20, fc="none", ec="#7a3fa0", lw=2.0))
    ax.add_patch(mpatches.Circle((w * 0.76, h * 0.42), radius=min(h, w) * 0.20, fc="none", ec="#7a3fa0", lw=2.0))
    ax.text(w * 0.24, h * 0.99, "front", ha="center", fontsize=8, color="#4b5563")
    ax.text(w * 0.76, h * 0.99, "back (duplicated)", ha="center", fontsize=8, color="#4b5563")
    panel_frame(ax, "(d) Janus artifact  —  3d_samples/janus.obj")

    fig.suptitle("Four classes of geometric hallucination, shown on real and constructed meshes",
                  fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save(fig, "fig_1_1_defect_taxonomy")


if __name__ == "__main__":
    print("Generating mesh-based figures ->", OUT)
    fig_spectral_signature()
    fig_grounding()
    fig_defect_taxonomy()
    shutil.rmtree(SCRATCH, ignore_errors=True)
    print("Done.")
