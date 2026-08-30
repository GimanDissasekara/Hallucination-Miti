"""Refinement optimizers — pluggable interface + implementations. v2.

The loop calls ``reset()`` once per new mesh, then ``step()`` each outer
iteration with per-vertex weights from the grounding stage.

Available optimizers
--------------------
* :class:`AnchoredLaplacianOptimizer` — uniform/cotangent Laplacian smoothing
  anchored to the initial vertices, with per-outer-iteration learning-rate
  decay and hard displacement clamping.
* :class:`TaubinOptimizer` — weighted λ|μ Taubin smoothing (non-shrinking).
* :class:`ClipGuidedOptimizer` — differentiably renders the mesh and takes a
  gradient step toward matching the input photo's CLIP embedding. Photo-
  specific but weak (see its docstring for measured similarity margins).
  Compose it ahead of a Laplacian optimizer via :class:`CompositeOptimizer`
  — it applies no smoothing of its own.
* :class:`SDSOptimizer` — Score Distillation Sampling via a frozen Stable
  Diffusion 1.5 teacher; pulls toward "looks like a plausible real object" in
  general (not photo-specific — complements ``ClipGuidedOptimizer`` rather
  than replacing it). Needs CUDA + several GB VRAM; no-ops gracefully
  otherwise.
* :class:`CompositeOptimizer` — chains several optimizers in sequence.

All share the operator math from :mod:`optimizer` (single implementation).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Protocol, Tuple

import numpy as np
import trimesh

from optimizer import refine_mesh, taubin_smooth


def _grad_conditioner(mesh: trimesh.Trimesh, device, rounds: int, project_normals: bool):
    """Build a closure that turns a raw per-vertex update field into a
    spatially coherent correction field.

    Applied to the DISPLACEMENT produced by each Adam step (not the gradient):
    Adam's per-coordinate normalisation makes its first steps essentially
    ``lr * sign(grad)`` — every coordinate moves the same distance in whatever
    direction the noisy render gradient pointed, which both crumples the
    surface into high-frequency fuzz and defeats any conditioning applied to
    the gradient beforehand. Conditioning the displacement instead exploits
    that sign structure: where neighbouring vertices agree, the averaged step
    survives at nearly full size; where they are random noise, it cancels
    toward zero. Two operations:

    * **Graph diffusion** (``rounds`` Jacobi averages over the 1-ring): keeps
      the low-frequency, regional component of the signal — the part that can
      represent a real shape correction — and discards per-vertex jitter.
    * **Normal projection** (``project_normals``): keeps only the in/out
      component of the movement. Tangential drift cannot change the silhouette
      (the only thing the image losses actually observe) — it can only slide
      vertices across the surface and crumple the triangulation.

    Returns ``None`` when the mesh has no edges (nothing to diffuse over).
    """
    import torch

    edges = np.asarray(mesh.edges_unique, dtype=np.int64)
    if edges.size == 0:
        return None
    n = int(mesh.vertices.shape[0])

    idx = torch.from_numpy(np.concatenate([edges, edges[:, ::-1]]).T.copy()).to(device)
    vals = torch.ones(idx.shape[1], dtype=torch.float32, device=device)
    adj = torch.sparse_coo_tensor(idx, vals, (n, n)).coalesce()
    deg = torch.sparse.sum(adj, dim=1).to_dense().clamp_min(1.0).unsqueeze(-1)

    normals = None
    if project_normals:
        nrm = np.nan_to_num(np.asarray(mesh.vertex_normals, dtype=np.float32))
        normals = torch.from_numpy(nrm.copy()).to(device)

    def condition(grad: "torch.Tensor") -> "torch.Tensor":
        g = grad
        for _ in range(max(0, int(rounds))):
            g = (g + torch.sparse.mm(adj, g)) / (1.0 + deg)
        if normals is not None:
            g = (g * normals).sum(dim=-1, keepdim=True) * normals
        return g

    return condition


def _scale_attr(obj, name: str, factor: float) -> None:
    """Set ``obj.name = base * factor``, capturing the original value once.

    Used by :meth:`scale_steps` so the loop can back an optimizer off after a
    destructive iteration and later restore full strength (``factor=1.0``)
    without the optimizer needing to remember its own defaults.
    """
    base_name = f"_base_{name}"
    if not hasattr(obj, base_name):
        setattr(obj, base_name, getattr(obj, name))
    setattr(obj, name, getattr(obj, base_name) * float(factor))


class MeshOptimizer(Protocol):
    """Pluggable optimizer interface for mesh refinement.

    The loop calls `reset()` once per new mesh, then `step()` each outer
    iteration with per-vertex weights. Optimizers may optionally implement
    ``scale_steps(factor)`` to shrink (factor<1) or restore (factor=1) their
    step size when the loop backtracks a rejected edit.
    """

    def reset(self, mesh: trimesh.Trimesh) -> None: ...

    def step(self, mesh: trimesh.Trimesh, weights: np.ndarray, outer_iter: int) -> trimesh.Trimesh: ...


@dataclass
class AnchoredLaplacianOptimizer:
    """Laplacian smoothing anchored to the initial vertices.

    Update rule (per inner step)::

        v <- v - lr_t * (lambda_geo * Lap(v) + lambda_distill * (v - v_anchor)) * w

    Improvements over v1
    --------------------
    * ``use_cotangent``  — area/angle-aware cotangent Laplacian.
    * ``lr_decay``       — learning rate decays across *outer* iterations,
      so early loop rounds correct aggressively and later rounds fine-tune.
    * ``clamp_fraction`` — per-step displacement clamped to a fraction of the
      bounding-box diagonal (prevents vertex explosions).
    * ``adaptive_schedule`` — ramp the energy weights across the loop: start
      denoise-heavy (high ``lambda_geo``) to smooth away hallucinated spikes,
      then ramp toward fidelity-heavy (high ``lambda_distill_end``) so the
      recovered true shape is *locked in* and not over-smoothed in late rounds.
      ``total_outer`` (set by the loop) defines the ramp horizon.
    * The anchor persists across outer iterations (and re-initialises
      automatically when topology repair changes the vertex count).
    """

    inner_steps: int = 5
    lr: float = 0.15
    lambda_geo: float = 0.7
    lambda_distill: float = 0.3
    use_cotangent: bool = False
    lr_decay: float = 0.9
    lr_tol: float = 1e-6
    clamp_fraction: float = 0.01

    # Adaptive energy schedule (Lever B3): interpolate the weights from
    # (lambda_geo, lambda_distill) at iter 0 to (lambda_geo_end,
    # lambda_distill_end) at the final iter. Off by default for back-compat.
    adaptive_schedule: bool = False
    lambda_geo_end: float = 0.35
    lambda_distill_end: float = 0.6
    total_outer: int = 1
    # A regularizer, not guidance: smoothing removes high-frequency hallucination
    # noise and only ever shrinks area slightly, so the loop keeps it at full
    # strength (it does the safe correction) while backing off guidance.
    is_guidance: bool = False

    _anchor: np.ndarray | None = None

    def reset(self, mesh: trimesh.Trimesh) -> None:
        self._anchor = mesh.vertices.astype(np.float64).copy()

    def scale_steps(self, factor: float) -> None:
        _scale_attr(self, "lr", factor)
        _scale_attr(self, "clamp_fraction", factor)

    def _schedule(self, outer_iter: int) -> tuple[float, float]:
        """Return the (lambda_geo, lambda_distill) for this outer iteration."""
        if not self.adaptive_schedule or self.total_outer <= 1:
            return self.lambda_geo, self.lambda_distill
        t = min(1.0, max(0, int(outer_iter)) / float(self.total_outer - 1))
        lg = (1.0 - t) * self.lambda_geo + t * self.lambda_geo_end
        ld = (1.0 - t) * self.lambda_distill + t * self.lambda_distill_end
        return float(lg), float(ld)

    def step(self, mesh: trimesh.Trimesh, weights: np.ndarray, outer_iter: int) -> trimesh.Trimesh:
        if mesh.vertices.shape[0] == 0:
            return mesh
        if self._anchor is None or self._anchor.shape != mesh.vertices.shape:
            self.reset(mesh)

        outer_lr = self.lr * (self.lr_decay ** max(0, int(outer_iter)))
        if self.lr_tol > 0.0 and outer_lr < self.lr_tol:
            return mesh

        lambda_geo, lambda_distill = self._schedule(outer_iter)
        return refine_mesh(
            mesh,
            weights,
            iterations=self.inner_steps,
            lr=outer_lr,
            lambda_geo=lambda_geo,
            lambda_distill=lambda_distill,
            use_cotangent=self.use_cotangent,
            clamp_fraction=self.clamp_fraction,
            anchor=self._anchor,
        )


@dataclass
class TaubinOptimizer:
    """Weighted Taubin λ|μ smoothing — removes high-frequency noise without
    the volume shrinkage of plain Laplacian smoothing. Needs no anchor."""

    inner_steps: int = 5
    lamb: float = 0.5
    mu: float = -0.53

    def reset(self, mesh: trimesh.Trimesh) -> None:
        return None

    def step(self, mesh: trimesh.Trimesh, weights: np.ndarray, outer_iter: int) -> trimesh.Trimesh:
        if mesh.vertices.shape[0] == 0:
            return mesh
        return taubin_smooth(
            mesh,
            weights,
            iterations=self.inner_steps,
            lamb=self.lamb,
            mu=self.mu,
        )


@dataclass
class ClipGuidedOptimizer:
    """Image-conditioned correction: renders the mesh differentiably near the
    canonical frontal camera (the angle the input photo is assumed to match,
    see ``renderer.CANONICAL_VIEWS['front']``) and gradient-descends vertex
    positions to raise the render's CLIP similarity to the photo.

    This is the one optimizer in the loop that pulls toward an actual target
    instead of a self-referential smoothness prior — but a whole-image CLIP
    loss is a global/semantic signal, not a per-vertex one, so on its own it
    can produce noisy per-vertex drift. It applies no smoothing itself;
    compose it ahead of :class:`AnchoredLaplacianOptimizer` via
    :class:`CompositeOptimizer` so the Laplacian term keeps the surface
    coherent every outer iteration.

    Per-vertex ``weights`` from the grounding stage scale the gradient before
    the optimizer step, so correction concentrates where the critic/detectors
    (including :class:`~refinement.detectors.ImageReferenceDetector`) flagged
    a mismatch, rather than dragging the whole mesh uniformly toward the photo.

    Degrades to a no-op (returns the mesh unchanged) only if ``torch``,
    ``transformers``, or the CLIP weights are genuinely unavailable — same
    fallback discipline as the GNN critic. It never skips for mesh size:
    this renderer has no back-face culling (kept faces are orientation-
    corrected instead, since post-repair meshes here often have inconsistent
    winding), so its cost scales with the *full* face count — measured at
    roughly 0.5s/1000 faces for one forward pass at ``image_size=96`` on
    CPU. Above ``max_faces`` the mesh is cluster-decimated fresh *every
    inner step* (see ``clip_guidance.decimate_for_render``) instead of
    skipping or randomly dropping faces — nearby vertices are merged into a
    lower-detail proxy that keeps the whole silhouette, and because the
    merge is a differentiable mean, every original vertex still receives a
    gradient share (split with its cluster neighbours), not just whichever
    ones happened to survive a random cut.
    """

    reference_image: Optional[Path] = None
    camera_angles: Tuple[Tuple[float, float], ...] = ((0.0, 0.0),)
    image_size: int = 96
    inner_steps: int = 3
    lr: float = 0.02
    clamp_fraction: float = 0.01
    min_weight_floor: float = 0.05  # a little drift everywhere avoids a hard seam at the mask edge
    max_faces: int = 20_000
    # Loss composition. The CLIP term is a global/semantic appearance signal; on
    # its own it barely moves shape (measured similarity margins are tiny — see
    # the class docstring). The SILHOUETTE term is the geometric one: it renders
    # the mesh's soft alpha from the photo's viewpoint and descends the squared
    # difference against the photo's foreground mask, so a wrong OUTLINE produces
    # a gradient that pushes the actual boundary vertices in/out toward the
    # photo. This is what makes image-grounding correct *geometry* rather than
    # only nudge appearance. It cannot change topology (moving vertices can't
    # punch a new hole) — that is the repair stage's job — but it fixes
    # shape/proportion errors CLIP alone leaves untouched. Single-view by
    # necessity: one photo only pins the front silhouette. Off by default
    # (weight 0) so existing CLIP-only behaviour is unchanged.
    clip_weight: float = 1.0
    silhouette_weight: float = 0.0
    # Displacement conditioning (see _grad_conditioner): diffuse each Adam
    # step's displacement over the 1-ring `grad_smooth_rounds` times and keep
    # only the along-normal component. Without this, per-vertex CLIP updates
    # are neighbour-uncorrelated noise and the surface crumples into fuzz.
    grad_smooth_rounds: int = 3
    project_normals: bool = True
    # Guidance (vs. regularizer): CLIP/silhouette push the outline toward the
    # photo and can inflate area — backed off first on a rejected edit.
    is_guidance: bool = True

    _encoder: object = field(default=None, init=False, repr=False)
    _ref_embedding: object = field(default=None, init=False, repr=False)
    _unavailable: bool = field(default=False, init=False, repr=False)
    _sil_mask: object = field(default=None, init=False, repr=False)     # np full-res, or False if unavailable
    _sil_target: object = field(default=None, init=False, repr=False)   # torch (S,S), aligned per mesh

    def reset(self, mesh: trimesh.Trimesh) -> None:
        self._ref_embedding = None  # re-derive lazily; cheap to recompute once
        self._sil_target = None     # re-align the photo mask to the new mesh's silhouette

    def scale_steps(self, factor: float) -> None:
        _scale_attr(self, "lr", factor)
        _scale_attr(self, "clamp_fraction", factor)

    def step(self, mesh: trimesh.Trimesh, weights: np.ndarray, outer_iter: int) -> trimesh.Trimesh:
        if self.reference_image is None or mesh.vertices.shape[0] == 0 or self._unavailable:
            return mesh

        try:
            import torch
            from clip_guidance import get_clip_encoder
            from refinement.diffrender import RenderConfig, render
        except Exception:
            self._unavailable = True
            return mesh

        # The CLIP encoder is only needed for the CLIP term. With clip_weight=0
        # (silhouette-only correction) skip loading/running it entirely — a large
        # per-step saving on CPU.
        use_clip = self.clip_weight > 0.0
        encoder = None
        if use_clip:
            encoder = self._encoder or get_clip_encoder()
            if encoder is None:
                self._unavailable = True
                return mesh
            self._encoder = encoder

            if self._ref_embedding is None:
                try:
                    ref = encoder.encode_image_path(self.reference_image)
                    self._ref_embedding = torch.from_numpy(ref).unsqueeze(0)
                except Exception:
                    self._unavailable = True
                    return mesh

        from clip_guidance import decimate_for_render, mesh_vertex_colors, normalize_for_render

        # Load the photo's foreground mask once (silhouette term only).
        if self.silhouette_weight > 0 and self._sil_mask is None:
            from clip_guidance import load_foreground_mask
            m = load_foreground_mask(self.reference_image)
            self._sil_mask = m if m is not None else False

        verts_np = mesh.vertices.astype(np.float32)
        verts_t = torch.tensor(verts_np, requires_grad=True)
        w_t = torch.from_numpy(np.clip(weights, self.min_weight_floor, 1.0).astype(np.float32))
        colors = mesh_vertex_colors(mesh)  # real appearance if the mesh has any; else grey

        cfg = RenderConfig(image_size=self.image_size)
        diag = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
        max_step = self.clamp_fraction * max(diag, 1e-12)
        condition = _grad_conditioner(mesh, verts_t.device, self.grad_smooth_rounds,
                                      self.project_normals)

        use_sil = (self.silhouette_weight > 0 and self._sil_mask is not None
                   and self._sil_mask is not False)
        use_clip = self.clip_weight > 0

        opt = torch.optim.Adam([verts_t], lr=self.lr)
        for _ in range(max(1, self.inner_steps)):
            prev = verts_t.detach().clone()
            opt.zero_grad()
            clip_loss = verts_t.new_zeros(())
            sil_loss = verts_t.new_zeros(())
            for i, (az, el) in enumerate(self.camera_angles):
                verts_dec, faces_t, colors_dec = decimate_for_render(verts_t, mesh.faces, self.max_faces, colors=colors)
                render_verts = normalize_for_render(verts_dec)
                rgb, alpha = render(render_verts, faces_t, az, el, vertex_colors=colors_dec, cfg=cfg)
                if use_clip:
                    emb = encoder.encode_image(rgb)
                    sim = torch.nn.functional.cosine_similarity(emb, self._ref_embedding, dim=-1)
                    clip_loss = clip_loss + (1.0 - sim).mean()

                # Silhouette term on the reference (first / frontal) camera only:
                # the single photo pins that one view's outline. The photo mask is
                # aligned once to the mesh's own rendered silhouette (centroid +
                # size), so the loss measures shape, not framing (see
                # clip_guidance.align_mask_to_alpha).
                if use_sil and i == 0:
                    if self._sil_target is None:
                        from clip_guidance import align_mask_to_alpha
                        aligned = align_mask_to_alpha(
                            self._sil_mask, alpha.detach().cpu().numpy())
                        if aligned is not None:
                            self._sil_target = torch.from_numpy(aligned).to(
                                device=alpha.device, dtype=alpha.dtype)
                        else:
                            use_sil = False  # empty silhouette — disable for this run
                    if self._sil_target is not None:
                        sil_loss = sil_loss + ((alpha - self._sil_target) ** 2).mean()

            loss = verts_t.new_zeros(())
            if use_clip:
                loss = loss + self.clip_weight * clip_loss / len(self.camera_angles)
            if use_sil and self._sil_target is not None:
                loss = loss + self.silhouette_weight * sil_loss
            # Nothing rendered (mesh off-screen) or both terms disabled → no
            # gradient path; skip rather than crash on backward().
            if not loss.requires_grad:
                break
            loss.backward()
            if verts_t.grad is None:
                break  # nothing rendered (e.g. mesh entirely off-screen) — stop early
            opt.step()

            with torch.no_grad():
                delta = verts_t - prev
                if condition is not None:
                    delta = condition(delta)
                # Region weights gate the DISPLACEMENT, not the gradient:
                # Adam's per-coordinate normalisation cancels any static
                # per-vertex scaling of the gradient, so weighting there was
                # a silent no-op.
                delta = delta * w_t.unsqueeze(-1)
                norms = delta.norm(dim=-1, keepdim=True)
                factor = torch.clamp(max_step / norms.clamp_min(1e-12), max=1.0)
                verts_t.copy_(prev + delta * factor)

        result = mesh.copy()
        result.vertices = verts_t.detach().numpy().astype(np.float64)
        return result


@dataclass
class SDSOptimizer:
    """Score Distillation Sampling via a frozen Stable Diffusion 1.5 teacher
    (see ``sds_guidance.py``) — pulls the render toward the diffusion model's
    learned prior over plausible real-object appearance, independent of any
    specific photo (that's :class:`ClipGuidedOptimizer`'s job). The two are
    complementary and meant to be composed together via
    :class:`CompositeOptimizer`, ahead of :class:`AnchoredLaplacianOptimizer`
    for smoothing — this optimizer applies none of its own.

    A random camera angle is sampled fresh each inner step (not a fixed set)
    — standard SDS practice, and cheaper (one render per step instead of N).

    Not image-conditioned: this uses a fixed generic text prompt, not
    Zero-1-to-3-style image+pose conditioning (see module docstring in
    ``sds_guidance.py`` for why). Gradients here are a coarse, noisy signal
    by construction (SDS is famous for this even in well-resourced setups) —
    expect slower, less targeted movement than the CLIP path.

    Degrades to a no-op only if CUDA/diffusers aren't available or free VRAM
    is below the teacher's minimum — never for mesh size. Above ``max_faces``
    the mesh is cluster-decimated each inner step (see
    ``clip_guidance.decimate_for_render``) rather than randomly dropping
    faces — same shape-preserving, full-gradient-coverage approach as
    :class:`ClipGuidedOptimizer` (that cost ceiling is the differentiable
    renderer's; it's unrelated to the diffusion model's own — separate —
    VRAM cost).
    """

    inner_steps: int = 1
    lr: float = 0.01
    image_size: int = 96
    clamp_fraction: float = 0.01
    min_weight_floor: float = 0.05
    max_faces: int = 20_000
    guidance_scale: float = 7.5
    elevation_range: Tuple[float, float] = (-20.0, 20.0)
    seed: Optional[int] = None
    # Displacement conditioning (see _grad_conditioner). SDS gradients are the
    # noisiest signal in the whole loop — conditioning is not optional here.
    grad_smooth_rounds: int = 3
    project_normals: bool = True
    # Guidance (vs. regularizer): SDS moves vertices toward a learned prior and
    # can *inflate* surface area — the risky signal the loop backs off first
    # when an edit is rejected, while the safe smoother keeps correcting.
    is_guidance: bool = True

    _teacher: object = field(default=None, init=False, repr=False)
    _unavailable: bool = field(default=False, init=False, repr=False)
    _rng: object = field(default=None, init=False, repr=False)

    def reset(self, mesh: trimesh.Trimesh) -> None:
        return None

    def scale_steps(self, factor: float) -> None:
        _scale_attr(self, "lr", factor)
        _scale_attr(self, "clamp_fraction", factor)

    def step(self, mesh: trimesh.Trimesh, weights: np.ndarray, outer_iter: int) -> trimesh.Trimesh:
        if mesh.vertices.shape[0] == 0 or self._unavailable:
            return mesh

        try:
            import torch
            from clip_guidance import decimate_for_render, mesh_vertex_colors, normalize_for_render
            from refinement.diffrender import RenderConfig, render
            from sds_guidance import get_sds_teacher
        except Exception:
            self._unavailable = True
            return mesh

        teacher = self._teacher or get_sds_teacher()
        if teacher is None:
            self._unavailable = True
            return mesh
        self._teacher = teacher

        if self._rng is None:
            self._rng = np.random.default_rng(self.seed)

        device = teacher.device
        verts_np = mesh.vertices.astype(np.float32)
        verts_t = torch.tensor(verts_np, device=device, requires_grad=True)
        w_t = torch.tensor(np.clip(weights, self.min_weight_floor, 1.0).astype(np.float32), device=device)
        colors = mesh_vertex_colors(mesh)
        if colors is not None:
            colors = colors.to(device)

        cfg = RenderConfig(image_size=self.image_size)
        diag = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
        max_step = self.clamp_fraction * max(diag, 1e-12)
        condition = _grad_conditioner(mesh, device, self.grad_smooth_rounds,
                                      self.project_normals)

        opt = torch.optim.Adam([verts_t], lr=self.lr)
        for _ in range(max(1, self.inner_steps)):
            prev = verts_t.detach().clone()
            az = float(self._rng.uniform(0.0, 360.0))
            el = float(self._rng.uniform(*self.elevation_range))

            opt.zero_grad()
            verts_dec, faces_t, colors_dec = decimate_for_render(verts_t, mesh.faces, self.max_faces, colors=colors)
            render_verts = normalize_for_render(verts_dec)
            rgb, _alpha = render(render_verts, faces_t, az, el, vertex_colors=colors_dec, cfg=cfg)
            latents = teacher.encode_to_latent(rgb)
            loss = teacher.sds_loss(latents, guidance_scale=self.guidance_scale)
            loss.backward()

            if verts_t.grad is None:
                break
            opt.step()

            with torch.no_grad():
                delta = verts_t - prev
                if condition is not None:
                    delta = condition(delta)
                # Displacement-side weighting — see ClipGuidedOptimizer.step.
                delta = delta * w_t.unsqueeze(-1)
                norms = delta.norm(dim=-1, keepdim=True)
                factor = torch.clamp(max_step / norms.clamp_min(1e-12), max=1.0)
                verts_t.copy_(prev + delta * factor)

        result = mesh.copy()
        result.vertices = verts_t.detach().cpu().numpy().astype(np.float64)
        return result


@dataclass
class CompositeOptimizer:
    """Apply several optimizers in sequence each outer iteration."""

    optimizers: List[MeshOptimizer] = field(default_factory=list)

    def reset(self, mesh: trimesh.Trimesh) -> None:
        for opt in self.optimizers:
            opt.reset(mesh)

    def scale_steps(self, factor: float) -> None:
        # A rejected edit is (almost always) the guidance optimizers inflating
        # the surface, not the smoother. Back off only the guidance so the safe,
        # region-weighted smoother keeps correcting the flagged hallucination
        # hotspots at full strength — otherwise backing everything off would
        # mean the *identified* hallucinations stop getting corrected. If the
        # composite has no guidance (smoother-only), fall back to scaling all.
        guidance = [o for o in self.optimizers if getattr(o, "is_guidance", False)]
        targets = guidance if guidance else self.optimizers
        for opt in targets:
            fn = getattr(opt, "scale_steps", None)
            if callable(fn):
                fn(factor)

    def step(self, mesh: trimesh.Trimesh, weights: np.ndarray, outer_iter: int) -> trimesh.Trimesh:
        for opt in self.optimizers:
            mesh = opt.step(mesh, weights, outer_iter)
        return mesh
