"""Topology repair stage for the refinement loop.

Positional smoothing cannot change mesh topology, yet topology defects
(floating components, duplicate/degenerate faces, holes) dominate the
hallucination score. This stage performs the *structural* corrections the
optimizer cannot:

* floater removal (small disconnected components),
* duplicate vertex merging,
* degenerate / duplicate face removal,
* hole filling (small boundary loops),
* unreferenced vertex cleanup.

Every operation is applied defensively (best effort, version tolerant) and
reported in a :class:`RepairReport` so before/after effects are auditable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import trimesh

from optimizer import remove_small_components


@dataclass
class RepairConfig:
    # Volumetric re-extraction (see :func:`voxel_repair`). Runs FIRST when
    # enabled: it is the only stage that can fix defects the surface-local
    # operations below cannot reach (through-holes too large for boundary-loop
    # filling, interpenetrating shells, blobs joined only by a sliver).
    voxel_repair: bool = False
    voxel_resolution: int = 128
    voxel_close_radius: int = 2
    voxel_smooth_sigma: float = 0.8
    # Volumetric repair is a rewrite, not an edit: if it returns a mesh whose
    # area differs from the input by more than this it is treated as a failed
    # re-extraction (resolution too coarse for a thin-walled object) and
    # discarded in favour of the surface-local path.
    voxel_max_area_ratio: float = 2.5
    voxel_min_area_ratio: float = 0.4

    # Image-guided (visual-hull) carving during volumetric repair: use the input
    # photo's silhouette to carve the voxel occupancy so the repaired mesh's
    # front outline — AND its interior holes — match the photo. This is the only
    # part of the pipeline that fixes *topological* errors from the image (e.g.
    # restoring the two holes of an "8" a blob generator dropped). Single-view,
    # so it constrains the front silhouette only and leaves depth as an
    # extrusion. Requires voxel_repair=True and a reference_image.
    visual_hull: bool = False
    reference_image: object = None      # str | Path to the input photo

    remove_floaters: bool = True
    min_face_fraction: float = 0.01
    merge_vertices: bool = True
    remove_degenerate_faces: bool = True
    remove_duplicate_faces: bool = True
    fill_holes: bool = True
    # Aggressive hole/genus closing: repeatedly fill boundary loops and fix
    # winding/normals so the genus term of the score can actually move.
    aggressive_fill: bool = True
    fill_passes: int = 3
    fix_normals: bool = True


@dataclass
class RepairReport:
    vertices_before: int = 0
    vertices_after: int = 0
    faces_before: int = 0
    faces_after: int = 0
    components_before: int = 0
    components_after: int = 0
    genus_before: float = 0.0
    genus_after: float = 0.0
    holes_filled: bool = False
    watertight_after: bool = False
    voxel_repaired: bool = False
    voxel_note: str = ""
    #: Surface area immediately after repair. The refinement guard must use
    #: THIS as its reference, not the pre-repair area — see ``loop.py``.
    area_before: float = 0.0
    area_after: float = 0.0
    actions: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "vertices_before": self.vertices_before,
            "vertices_after": self.vertices_after,
            "faces_before": self.faces_before,
            "faces_after": self.faces_after,
            "components_before": self.components_before,
            "components_after": self.components_after,
            "genus_before": self.genus_before,
            "genus_after": self.genus_after,
            "holes_filled": self.holes_filled,
            "watertight_after": self.watertight_after,
            "voxel_repaired": self.voxel_repaired,
            "voxel_note": self.voxel_note,
            "area_before": self.area_before,
            "area_after": self.area_after,
            "actions": list(self.actions),
        }


def _genus(mesh: trimesh.Trimesh) -> float:
    """Estimate genus from the Euler characteristic (V - E + F = 2 - 2g)."""
    n = int(mesh.vertices.shape[0])
    if n == 0:
        return 0.0
    e = int(len(mesh.edges_unique))
    f = int(mesh.faces.shape[0])
    euler = float(n - e + f)
    return float((2.0 - euler) / 2.0)


def _count_components(mesh: trimesh.Trimesh) -> int:
    edges = mesh.edges_unique
    n = mesh.vertices.shape[0]
    if n == 0:
        return 0
    if len(edges) == 0:
        return n
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    A = csr_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
        shape=(n, n),
    )
    n_comp, _ = connected_components(A, directed=False)
    return int(n_comp)


def voxel_repair(
    mesh: trimesh.Trimesh,
    resolution: int = 128,
    close_radius: int = 2,
    smooth_sigma: float = 0.8,
    photo_mask: np.ndarray | None = None,
) -> tuple[trimesh.Trimesh | None, str]:
    """Rebuild the mesh volumetrically as a single watertight outer shell.

    Returns ``(mesh, note)``; ``mesh`` is ``None`` when re-extraction was not
    possible (missing optional dependency, empty/degenerate input), with the
    reason in ``note``.

    Why this exists, and why the surface-local repairs above are not enough:
    ``fill_holes`` triangulates *boundary loops*, so it can only close a hole
    that already has a clean rim. The defects that actually make a generated
    mesh not look like the photo — a wall blown out into a ragged gap, two
    blobs interpenetrating, a shell nested inside another — have no such rim,
    and no amount of vertex movement can remove them either (they are changes
    in genus and component count). Re-extracting from an occupancy volume
    fixes them *by construction*: whatever the input topology, the output is
    one closed surface.

    The pipeline mirrors the SDF re-extraction the Shap-E decoder already does
    (``scripts/shape_e_generate.py::_decode_clean_mesh``), but works on an
    arbitrary mesh, since by the time a mesh reaches this loop we may not have
    the generator's implicit field (Tripo3D, or any loaded ``.obj``):

    1. voxelise the surface onto a padded grid,
    2. **morphologically close** it — this is the step that seals holes, and
       it is why the guard cannot simply be "did the area change": the closing
       radius bounds the hole size we can repair,
    3. flood-fill the exterior from the grid border; everything unreachable
       becomes solid, which collapses interior shells and cavities,
    4. keep only the largest solid component (floaters die here),
    5. erode back by the closing radius so step 2 does not inflate the object,
    6. marching-cubes the (lightly blurred) occupancy at the 0.5 level.

    Vertex colors are carried over by nearest-neighbour lookup from the input,
    because the CLIP image-reference detector renders with real vertex colors
    and would otherwise see a flat grey object after repair.
    """
    if mesh.faces.shape[0] == 0 or mesh.vertices.shape[0] == 0:
        return None, "empty_mesh"

    try:
        from scipy import ndimage
        from skimage.measure import marching_cubes
    except Exception as exc:  # skimage is the only non-core dependency here
        return None, f"unavailable:{type(exc).__name__}"

    extents = mesh.extents
    largest_extent = float(np.max(extents)) if extents is not None else 0.0
    if not np.isfinite(largest_extent) or largest_extent <= 1e-9:
        return None, "degenerate_bounds"

    resolution = int(max(32, resolution))
    pitch = largest_extent / float(resolution)

    try:
        occupancy = mesh.voxelized(pitch=pitch).matrix.astype(bool)
    except Exception as exc:
        return None, f"voxelize_failed:{type(exc).__name__}"
    if not occupancy.any():
        return None, "voxelize_empty"

    # Pad so the flood fill always has exterior air to start from, and so the
    # closing dilation below never runs off the edge of the grid.
    pad = int(max(2, close_radius * 8 + 2))
    occupancy = np.pad(occupancy, pad, mode="constant", constant_values=False)

    # The closing radius must exceed HALF THE WIDEST HOLE, in voxels, or the
    # flood fill pours straight through the gap and floods the interior — at
    # which point "everything unreachable from outside" is just the shell
    # itself, and eroding that shell shatters it into fragments. We cannot
    # know the widest hole up front, so escalate the radius until the result
    # is a plausible solid, and report which radius did it.
    r0 = int(max(1, close_radius))
    candidates = [r for r in (r0, r0 * 2, r0 * 4, r0 * 8) if r <= resolution // 6]
    if not candidates:
        candidates = [r0]

    solid = None
    used_r = 0
    for r in candidates:
        candidate = _solidify(occupancy, r, ndimage)
        if candidate is None:
            continue
        # A leak is unmistakable in volume terms: a sealed object's solid
        # region is much bulkier than the thin shell it was built from, while
        # a leaked one is barely bigger than the dilated shell. Requiring the
        # solid to substantially exceed the shell's own voxel count separates
        # the two without needing to know anything about the object's shape.
        shell_voxels = float(ndimage.binary_dilation(occupancy, iterations=r).sum())
        if shell_voxels > 0 and float(candidate.sum()) < 1.25 * shell_voxels:
            continue                       # leaked — try a larger radius
        solid, used_r = candidate, r
        break

    if solid is None:
        return None, f"flood_fill_leaked:tried_radii={candidates}"

    # Undo the dilation so the closing does not leave the object fattened.
    # Erosion can disconnect a shape, so re-select the largest component after.
    if used_r:
        eroded = ndimage.binary_erosion(solid, iterations=used_r)
        eroded = _largest_component(eroded, ndimage)
        if eroded is not None and eroded.any():
            solid = eroded

    # Image-guided visual-hull carve (opt-in): remove voxels that project onto
    # the photo's background, so holes present in the photo (an "8"'s two holes,
    # a mug handle's gap) are cut back into the otherwise-filled solid. This is
    # the only stage that can add photo-correct TOPOLOGY.
    carve_note = ""
    if photo_mask is not None and solid.any():
        occ_index = np.argwhere(solid)                       # (K,3) grid indices
        centers = (occ_index.astype(np.float64) - pad + 0.5) * pitch \
            + np.asarray(mesh.bounds[0], dtype=np.float64)   # mesh coords
        centre = mesh.vertices.mean(axis=0)
        scale = float(np.linalg.norm(mesh.vertices - centre, axis=1).max())
        if scale > 1e-9:
            centers_norm = (centers - centre) / scale
            carved, carve_note = image_guided_carve(
                solid, centers_norm, occ_index, photo_mask,
                render_size=max(96, resolution),
            )
            # Keep the carve only if it removed a plausible amount (a real hole,
            # not a catastrophic mis-alignment that ate the object). Then take
            # the largest component so any carved-off crumbs are dropped.
            carved_frac = 1.0 - float(carved.sum()) / max(1.0, float(solid.sum()))
            if carved.any() and 0.0 < carved_frac < 0.6:
                carved = _largest_component(carved, ndimage)
                if carved is not None and carved.any():
                    solid = carved
            elif carved_frac >= 0.6:
                carve_note = f"carve_rejected:{carved_frac*100:.0f}%_too_much"

    # Marching cubes on a blurred occupancy field: the blur turns the blocky
    # 0/1 grid into a smooth implicit function so the extracted surface is not
    # visibly voxel-stepped.
    field = solid.astype(np.float32)
    if smooth_sigma > 0:
        field = ndimage.gaussian_filter(field, sigma=float(smooth_sigma))
    if not (field.min() < 0.5 < field.max()):
        return None, "no_level_set"

    try:
        verts, faces, _normals, _values = marching_cubes(field, level=0.5)
    except Exception as exc:
        return None, f"marching_cubes_failed:{type(exc).__name__}"
    if len(faces) == 0:
        return None, "marching_cubes_empty"

    # Back to the input's coordinate frame: undo the pad, scale by the voxel
    # pitch, and re-origin at the mesh's bounding-box corner. Staying in the
    # original frame matters — the loop compares against the input photo from
    # fixed camera angles, so a shifted or rescaled mesh would read as a
    # regression even if the geometry improved.
    verts = (verts - pad) * pitch + np.asarray(mesh.bounds[0], dtype=np.float64)

    repaired = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    # Marching cubes on a "solid=1 inside" field yields inward-facing winding;
    # left as-is the mesh renders black (back-faces toward the camera) and any
    # normal-consistency check reads ~180 deg wrong. fix_normals uses the
    # watertight volume sign to orient every face outward.
    try:
        repaired.fix_normals()
    except Exception:
        pass
    _transfer_vertex_colors(mesh, repaired)
    note = f"ok:res={resolution},close_r={used_r},pitch={pitch:.5f}"
    if carve_note:
        note += f",{carve_note}"
    return repaired, note


def image_guided_carve(
    solid: np.ndarray,
    voxel_centers_norm: np.ndarray,
    occ_index: np.ndarray,
    photo_mask: np.ndarray,
    render_size: int = 160,
    fov_deg: float = 45.0,
    camera_dist: float = 3.0,
) -> tuple:
    """Visual-hull carve: remove voxels that project onto the photo BACKGROUND.

    This is the image-grounded half of repair. Volumetric re-extraction fixes
    topology geometrically (one watertight shell) but is *blind to the photo* —
    it cannot know that an "8" is supposed to have two holes, so it fills them.
    A single-view visual hull supplies exactly that missing constraint: every
    voxel whose projection lands on background in the photo is carved away.
    Background *enclosed by* foreground (the holes of an "8", the gap of a mug
    handle) carves a tunnel straight through the solid — creating topology that
    no vertex-moving optimiser can (see the silhouette-loss scope note).

    Projection uses the renderer's canonical front convention (az=0/el=0,
    perspective divide), so it lines up with every other image-grounded stage.
    The photo mask is aligned to the mesh's own projected silhouette by
    centroid + area-radius (:func:`clip_guidance.align_mask_to_alpha`), so the
    carve measures shape, not the arbitrary framing of the photo.

    Single-view limits, stated honestly: it can only carve concavities visible
    in this one silhouette, and it extrudes the cut through the FULL depth (a
    hole is punched all the way through). For a flat-ish, front-facing object
    (numerals, logos, silhouette-defined shapes) that is correct; for a deep
    object it would over-carve, which is why this is opt-in, guarded by an
    area-ratio check by the caller, and never the default repair path.

    Parameters mirror the voxel grid the caller already built:
    ``solid`` is the (nx,ny,nz) occupancy; ``occ_index`` is the (K,3) integer
    grid indices of its occupied voxels; ``voxel_centers_norm`` is those same K
    voxels' centres, already normalised into the render frame (centre-subtracted,
    unit-scaled) exactly as ``clip_guidance.normalize_for_render`` does for the
    mesh. Returns ``(carved_solid, note)``.
    """
    try:
        from scipy import ndimage
        from clip_guidance import align_mask_to_alpha
    except Exception as exc:
        return solid, f"carve_unavailable:{type(exc).__name__}"
    if occ_index.shape[0] == 0:
        return solid, "carve_no_voxels"

    S = int(render_size)
    # Perspective projection, renderer convention (diffrender.project with
    # R=identity for az=0/el=0): image X = world X, image Y = -world Y.
    cx, cy, cz = voxel_centers_norm[:, 0], voxel_centers_norm[:, 1], voxel_centers_norm[:, 2]
    neg_depth = np.clip(camera_dist - cz, 1e-6, None)
    f = (S / 2.0) / np.tan(np.radians(fov_deg / 2.0))
    px = f * cx / neg_depth + S / 2.0
    py = -f * cy / neg_depth + S / 2.0
    pxi = np.clip(np.round(px).astype(np.int64), 0, S - 1)
    pyi = np.clip(np.round(py).astype(np.int64), 0, S - 1)

    # Mesh's own silhouette in the render frame. Individual voxel projections
    # are sparse (many pixels between hits), so close + fill into a SOLID
    # silhouette before aligning — otherwise the alignment chases speckle.
    mesh_sil = np.zeros((S, S), dtype=bool)
    mesh_sil[pyi, pxi] = True
    mesh_sil = ndimage.binary_closing(mesh_sil, iterations=2)
    mesh_sil = ndimage.binary_fill_holes(mesh_sil)
    if mesh_sil.sum() < 4:
        return solid, "carve_empty_silhouette"

    aligned = align_mask_to_alpha(photo_mask, mesh_sil.astype(np.float32))
    if aligned is None:
        return solid, "carve_align_failed"
    fg = aligned > 0.5

    # Carve ONLY the photo's ENCLOSED holes — background pixels the foreground
    # surrounds (an "8"'s two holes), i.e. holes = fill(fg) − fg. Deliberately
    # NOT the outer background: the solid's own extent already bounds the
    # outline, and carving raw outer background just eats the boundary into
    # noise (the genus-2→8 failure of the first version). Restricting to
    # enclosed holes is what makes the carve add clean, photo-correct topology.
    holes = ndimage.binary_fill_holes(fg) & ~fg
    holes = ndimage.binary_opening(holes, iterations=1)
    if not holes.any():
        return solid, "carve_no_holes"

    # Keep only SUBSTANTIAL enclosed holes. A glossy object photographs with
    # specular highlights that the background segmentation reads as small
    # enclosed background regions; carving those punches spurious tunnels (the
    # genus-2→6 failure on the shiny "8"). A real structural hole — the loops of
    # an "8", a mug-handle gap — is a large fraction of the foreground, so an
    # area floor cleanly separates the two.
    fg_area = float(fg.sum())
    min_hole = max(8.0, 0.03 * fg_area)          # >=3% of the foreground
    labeled, n_holes = ndimage.label(holes)
    if n_holes == 0:
        return solid, "carve_no_holes"
    kept = np.zeros_like(holes)
    n_kept = 0
    for lab in range(1, n_holes + 1):
        region = labeled == lab
        if region.sum() >= min_hole:
            kept |= region
            n_kept += 1
    if not kept.any():
        return solid, f"carve_holes_too_small:{n_holes}_speckle"
    holes = kept

    in_hole = holes[pyi, pxi]
    if not in_hole.any():
        return solid, "carve_noop"

    carved = solid.copy()
    drop = occ_index[in_hole]
    carved[drop[:, 0], drop[:, 1], drop[:, 2]] = False
    frac = float(in_hole.mean())
    return carved, f"carved:{n_kept}holes,{frac*100:.0f}%_in_holes"


def _largest_component(mask: np.ndarray, ndimage):
    """Keep only the largest connected region of a boolean volume."""
    labels, n = ndimage.label(mask)
    if n == 0:
        return None
    if n == 1:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0                            # background
    return labels == int(np.argmax(sizes))


def _solidify(occupancy: np.ndarray, radius: int, ndimage):
    """Surface occupancy → filled solid, using a closing of ``radius`` voxels.

    Dilates the shell to seal holes, flood-fills the exterior air inward from
    the grid border, marks everything unreachable as solid (which also
    collapses interior shells and cavities), and keeps the largest region so
    disconnected floaters are dropped. Returns ``None`` if nothing solid
    remains.
    """
    shell = ndimage.binary_dilation(occupancy, iterations=radius) if radius else occupancy

    labels, _ = ndimage.label(~shell)
    border = np.concatenate([
        labels[0].ravel(), labels[-1].ravel(),
        labels[:, 0].ravel(), labels[:, -1].ravel(),
        labels[:, :, 0].ravel(), labels[:, :, -1].ravel(),
    ])
    exterior_labels = np.unique(border)
    exterior = np.isin(labels, exterior_labels[exterior_labels != 0])

    return _largest_component(~exterior, ndimage)


def _transfer_vertex_colors(source: trimesh.Trimesh, target: trimesh.Trimesh) -> None:
    """Nearest-neighbour copy of vertex colors from ``source`` onto ``target``.

    Best effort: re-extraction produces entirely new vertices, and a colorless
    mesh renders flat grey, which would silently degrade the CLIP comparison
    against the input photo.
    """
    try:
        colors = source.visual.vertex_colors
    except Exception:
        return
    if colors is None or len(colors) != source.vertices.shape[0]:
        return
    try:
        from scipy.spatial import cKDTree

        _dist, idx = cKDTree(source.vertices).query(target.vertices, k=1)
        target.visual.vertex_colors = np.asarray(colors)[idx]
    except Exception:
        pass


def repair_topology(mesh: trimesh.Trimesh, config: RepairConfig | None = None):
    """Apply structural repairs; returns ``(repaired_mesh, RepairReport)``.

    The input mesh is not modified; a repaired copy is returned.
    """
    config = config or RepairConfig()
    report = RepairReport(
        vertices_before=int(mesh.vertices.shape[0]),
        faces_before=int(mesh.faces.shape[0]),
        components_before=_count_components(mesh),
        genus_before=_genus(mesh),
    )

    try:
        report.area_before = float(mesh.area)
    except Exception:
        report.area_before = 0.0

    repaired = mesh.copy()

    # ── Stage 0: volumetric re-extraction ────────────────────────────────────
    # Runs before everything else: when it succeeds the result is already a
    # single watertight shell, and the surface-local passes below then have
    # almost nothing left to do (they stay enabled as a safety net, and as the
    # full repair path when re-extraction is disabled or bails out).
    if config.voxel_repair:
        # Image-guided carve: load the photo's foreground mask so the volumetric
        # rebuild can restore holes/outline the generator dropped (see
        # image_guided_carve). Only when explicitly enabled AND a photo is
        # available — otherwise the rebuild stays purely geometric.
        photo_mask = None
        if config.visual_hull and config.reference_image is not None:
            try:
                from clip_guidance import load_foreground_mask
                photo_mask = load_foreground_mask(config.reference_image)
            except Exception:
                photo_mask = None
        rebuilt, note = voxel_repair(
            repaired,
            resolution=config.voxel_resolution,
            close_radius=config.voxel_close_radius,
            smooth_sigma=config.voxel_smooth_sigma,
            photo_mask=photo_mask,
        )
        report.voxel_note = note
        if rebuilt is not None:
            # Sanity-check the rewrite. Voxelising a thin-walled object at too
            # coarse a pitch can either dissolve it or fatten it into a brick;
            # both show up as a wild area ratio, and in that case the original
            # topology — defects and all — is the better starting point.
            ratio = (
                float(rebuilt.area) / report.area_before
                if report.area_before > 1e-12 else 0.0
            )
            if config.voxel_min_area_ratio <= ratio <= config.voxel_max_area_ratio:
                repaired = rebuilt
                report.voxel_repaired = True
                report.voxel_note = f"{note},area_ratio={ratio:.2f}"
                report.actions.append("voxel_reextracted")
            else:
                report.voxel_note = f"rejected:area_ratio={ratio:.2f}"

    # Merge duplicate vertices FIRST: many exported meshes are polygon soup
    # (each face owns private vertices), which makes face-adjacency see
    # thousands of fake "components". Floater detection is only meaningful
    # on the merged connectivity.
    if config.merge_vertices:
        try:
            before = repaired.vertices.shape[0]
            # merge_tex/merge_norm must be forced True: trimesh's default
            # merge_vertices() treats vertices with different UV or normal
            # data as distinct even at identical positions, which is exactly
            # what leaves texture-seam duplicates unwelded (Ch.6, "Mesh
            # Ingestion and the Vertex-Welding Requirement") and was a no-op
            # on every UV-mapped mesh despite reporting success elsewhere.
            repaired.merge_vertices(merge_tex=True, merge_norm=True)
            if repaired.vertices.shape[0] < before:
                report.actions.append("merged_vertices")
        except Exception:
            pass

    if config.remove_floaters:
        cleaned = remove_small_components(repaired, min_face_fraction=config.min_face_fraction)
        if cleaned is not repaired:
            report.actions.append("removed_floaters")
            repaired = cleaned

    if config.remove_degenerate_faces:
        try:
            mask = repaired.nondegenerate_faces()
            if not bool(np.all(mask)):
                repaired.update_faces(mask)
                report.actions.append("removed_degenerate_faces")
        except Exception:
            pass

    if config.remove_duplicate_faces:
        try:
            mask = repaired.unique_faces()
            if not bool(np.all(mask)):
                repaired.update_faces(mask)
                report.actions.append("removed_duplicate_faces")
        except Exception:
            pass

    if config.fill_holes:
        # Aggressive multi-pass hole closing: each fill_holes pass can expose
        # new small boundary loops once the larger ones are triangulated, and
        # winding/normal fixes keep the newly added faces consistent. This is
        # what actually moves the genus term of the hallucination score.
        passes = max(1, int(config.fill_passes)) if config.aggressive_fill else 1
        any_filled = False
        for _ in range(passes):
            try:
                filled = bool(trimesh.repair.fill_holes(repaired))
            except Exception:
                filled = False
            if config.fix_normals:
                try:
                    trimesh.repair.fix_winding(repaired)
                    trimesh.repair.fix_normals(repaired)
                except Exception:
                    pass
            any_filled = any_filled or filled
            if not filled:
                break
        if any_filled:
            report.holes_filled = True
            report.actions.append("filled_holes")

    try:
        repaired.remove_unreferenced_vertices()
    except Exception:
        pass

    report.vertices_after = int(repaired.vertices.shape[0])
    report.faces_after = int(repaired.faces.shape[0])
    report.components_after = _count_components(repaired)
    report.genus_after = _genus(repaired)
    try:
        report.area_after = float(repaired.area)
    except Exception:
        report.area_after = report.area_before
    try:
        report.watertight_after = bool(repaired.is_watertight)
    except Exception:
        report.watertight_after = False
    return repaired, report
