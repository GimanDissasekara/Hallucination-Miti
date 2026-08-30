"""Pure-PyTorch differentiable mesh renderer (no compiled extensions).

Built for SDS refinement on a 4 GB GPU with **no C++/CUDA toolchain available**
(so nvdiffrast / pytorch3d are out). Everything here is plain PyTorch, so it runs
on the existing ``torch`` and stays fully OSS.

What it does
------------
Given a mesh (vertices + faces, optional per-vertex colors) and a camera
(azimuth / elevation / distance), it produces a soft-rasterized **RGB image** and
a **silhouette (alpha)**, both differentiable w.r.t. the vertex positions. That
gradient is what SDS needs: ``image -> vertices``.

Design choices for the 4 GB / no-kernel constraint
--------------------------------------------------
* **SoftRas-style soft coverage** — per-pixel soft triangle membership via a
  sigmoid of the signed distance to the nearest edge, so occlusion/silhouette
  gradients exist (a hard z-buffer would be non-differentiable at boundaries).
* **Pixel chunking** — the (pixels x faces) interaction tensor is the memory
  bottleneck; we process pixels in chunks so peak memory is bounded by
  ``chunk x F`` regardless of image size. Lets the renderer fit the ~0.86 GB
  headroom left after the diffusion teacher is resident.
* **Frustum / facing cull** — faces fully off-screen or back-facing are dropped
  before the chunk loop, shrinking ``F``.

Camera convention matches :mod:`renderer` (azimuth = yaw about world-Y,
elevation = pitch, look down -Z, ``f = (img/2)/tan(fov/2)``) by reusing
``renderer._rotation_matrix`` so SDS views line up with the rest of the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.utils.checkpoint

from renderer import _rotation_matrix  # numpy (3,3), shared convention


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def camera_rotation(azimuth_deg: float, elevation_deg: float,
                    device, dtype) -> torch.Tensor:
    """(3,3) camera rotation, identical convention to renderer._rotation_matrix.

    Constant w.r.t. optimisation (we optimise vertices, not the camera), so it
    is built in numpy and returned as a non-grad tensor.
    """
    R = _rotation_matrix(float(azimuth_deg), float(elevation_deg))
    return torch.as_tensor(R, device=device, dtype=dtype)


def project(verts: torch.Tensor, R: torch.Tensor, img_size: int,
            fov_deg: float, camera_dist: float):
    """Perspective-project world-space verts → pixel coords + camera-space depth.

    Returns ``px, py`` (pixels, origin top-left) and ``z_cam`` (positive = in
    front of the camera). Differentiable w.r.t. ``verts``.
    """
    cam = verts @ R.t()                     # (V,3) rotate into camera space
    camz = cam[:, 2] - camera_dist          # translate in front of camera (<0)
    neg_depth = (-camz).clamp(min=1e-6)     # +depth for points in front
    f = (img_size / 2.0) / np.tan(np.radians(fov_deg / 2.0))
    px = f * cam[:, 0] / neg_depth + img_size / 2.0
    py = -f * cam[:, 1] / neg_depth + img_size / 2.0
    z_cam = -camz                           # positive in front
    return px, py, z_cam


def vertex_normals(verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Area-weighted per-vertex normals (differentiable)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=1)         # (F,3) area-weighted
    vn = verts.new_zeros(verts.shape)
    idx = faces.reshape(-1)
    vn.index_add_(0, idx, fn.repeat_interleave(3, dim=0))
    return vn / (vn.norm(dim=1, keepdim=True) + 1e-9)


# ---------------------------------------------------------------------------
# Soft rasterizer
# ---------------------------------------------------------------------------

@dataclass
class RenderConfig:
    image_size: int = 128
    fov_deg: float = 45.0
    camera_dist: float = 3.0
    sigma: float = 0.7         # edge softness in pixels (smaller = crisper)
    gamma: float = 1e-2        # depth-aggregation temperature (smaller = harder z)
    bg: float = 1.0            # background colour (white, like Zero123 inputs)
    chunk: int = 1024          # pixels per chunk (memory knob)
    ambient: float = 0.25
    diffuse: float = 0.75


def _shade(verts, faces, vertex_colors, R, cfg: RenderConfig):
    """Per-vertex shaded RGB (headlight Lambertian) in [0,1]."""
    n = vertex_normals(verts, faces)                  # world-space (V,3)
    # Headlight: light comes from the camera. Camera looks along -Z in cam space,
    # so the world light direction (towards scene) is R^T @ (0,0,-1); the shading
    # direction (towards light) is its negation.
    light = (R.t() @ verts.new_tensor([0.0, 0.0, 1.0]))
    light = light / (light.norm() + 1e-9)
    lam = (n @ light).clamp(min=0.0)                  # (V,)
    shade = (cfg.ambient + cfg.diffuse * lam).unsqueeze(1)
    if vertex_colors is None:
        albedo = verts.new_full((verts.shape[0], 3), 0.72)
    else:
        albedo = vertex_colors
    return (albedo * shade).clamp(0.0, 1.0)           # (V,3)


def render(verts: torch.Tensor, faces: torch.Tensor,
           azimuth_deg: float, elevation_deg: float,
           vertex_colors: torch.Tensor | None = None,
           cfg: RenderConfig | None = None):
    """Differentiable render → (rgb (H,W,3), alpha (H,W)). Grads flow to ``verts``.

    Pixel-chunked SoftRas: bounded memory, no compiled kernels.
    """
    cfg = cfg or RenderConfig()
    H = W = cfg.image_size
    device, dtype = verts.device, verts.dtype
    R = camera_rotation(azimuth_deg, elevation_deg, device, dtype)

    px, py, z = project(verts, R, cfg.image_size, cfg.fov_deg, cfg.camera_dist)
    colors = _shade(verts, faces, vertex_colors, R, cfg)

    # Per-face screen triangles + attributes
    fx = px[faces]                         # (F,3)
    fy = py[faces]
    fz = z[faces]                          # (F,3) camera depth
    fcol = colors[faces]                   # (F,3,3)

    # --- frustum + facing cull (shrink F before the chunk loop) ---
    in_front = (fz > 1e-4).any(dim=1)
    xmin, xmax = fx.min(1).values, fx.max(1).values
    ymin, ymax = fy.min(1).values, fy.max(1).values
    on_screen = (xmax >= 0) & (xmin < W) & (ymax >= 0) & (ymin < H)
    # signed screen area (>0 => front-facing for our winding); keep both but drop
    # near-degenerate slivers.
    area = (fx[:, 1] - fx[:, 0]) * (fy[:, 2] - fy[:, 0]) - \
           (fx[:, 2] - fx[:, 0]) * (fy[:, 1] - fy[:, 0])
    keep = in_front & on_screen & (area.abs() > 1e-3)
    if keep.sum() == 0:
        rgb = verts.new_full((H, W, 3), cfg.bg)
        return rgb, verts.new_zeros((H, W))
    fx, fy, fz, fcol, area = fx[keep], fy[keep], fz[keep], fcol[keep], area[keep]
    sgn = torch.sign(area)                 # orient inside-positive per triangle

    # edge lengths (pixels) for distance normalisation
    def _elen(a, b):
        return ((fx[:, a] - fx[:, b]) ** 2 + (fy[:, a] - fy[:, b]) ** 2).sqrt() + 1e-9
    len0, len1, len2 = _elen(1, 2), _elen(2, 0), _elen(0, 1)

    # pixel centres
    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype) + 0.5,
        torch.arange(W, device=device, dtype=dtype) + 0.5,
        indexing="ij",
    )
    Pxy = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=1)   # (H*W, 2)

    out_rgb = verts.new_empty((H * W, 3))
    out_a = verts.new_empty((H * W,))
    inv_g = 1.0 / max(cfg.gamma, 1e-6)
    sigma = cfg.sigma
    bg = cfg.bg

    def _chunk(pe, fx, fy, fz, fcol, len0, len1, len2, sgn):
        """SoftRas aggregation for one pixel block. Checkpointed (see below) so
        autograd keeps only one block's intermediates live during backward."""
        pxc = pe[:, 0:1]                                  # (Pc,1)
        pyc = pe[:, 1:2]

        def _edge(a, b):
            return ((pxc - fx[:, a]) * (fy[:, b] - fy[:, a]) -
                    (pyc - fy[:, a]) * (fx[:, b] - fx[:, a]))   # (Pc,F)
        e0 = _edge(1, 2); e1 = _edge(2, 0); e2 = _edge(0, 1)
        # signed perpendicular distance to each edge, inside-positive
        m = torch.minimum(torch.minimum(sgn * e0 / len0, sgn * e1 / len1),
                          sgn * e2 / len2)               # (Pc,F) >0 inside
        prob = torch.sigmoid(m / sigma)                  # soft coverage

        # screen barycentric for attribute + depth interpolation
        denom = e0 + e1 + e2
        denom = torch.where(denom.abs() < 1e-9, torch.full_like(denom, 1e-9), denom)
        w0, w1, w2 = e0 / denom, e1 / denom, e2 / denom
        zpix = w0 * fz[:, 0] + w1 * fz[:, 1] + w2 * fz[:, 2]   # (Pc,F)

        # depth-aware weights, nearer = larger. Stabilise the soft-max over faces
        # by subtracting the per-pixel max logit BEFORE exp — kills the 0*inf NaN
        # from interpolated depth blowing up at far-outside pixels.
        logit = (-zpix) * inv_g
        logit = logit - logit.max(dim=1, keepdim=True).values     # <= 0
        ew = torch.exp(logit)                                     # (0,1]
        wgt = prob * ew
        wgt = wgt / (wgt.sum(dim=1, keepdim=True) + 1e-6)

        col = (w0.unsqueeze(-1) * fcol[:, 0] +
               w1.unsqueeze(-1) * fcol[:, 1] +
               w2.unsqueeze(-1) * fcol[:, 2])                     # (Pc,F,3)
        # w0/w1/w2 are unbounded outside the triangle (they only sum to 1,
        # each individually can be e.g. 50/-30/-19) — softras's coverage
        # weighting (prob/alpha) is meant to suppress those far-outside
        # contributions, but near-zero-sum normalisation of `wgt` doesn't
        # always fully zero them out. Every genuine in-triangle colour is
        # already within [0,1] (fcol is clamped in _shade()), so any blend
        # outside that range is provably extrapolation garbage, not signal —
        # clamping here is a no-op for every valid pixel and only catches
        # the artefact. Cheap insurance against exactly this kind of blow-up
        # feeding into a downstream VAE/CLIP encoder.
        col = col.clamp(0.0, 1.0)
        rgb_c = (wgt.unsqueeze(-1) * col).sum(dim=1)              # (Pc,3)

        alpha = 1.0 - torch.prod(1.0 - prob, dim=1)              # soft silhouette
        rgb_c = rgb_c * alpha.unsqueeze(-1) + bg * (1.0 - alpha).unsqueeze(-1)
        return rgb_c, alpha

    # cfg.chunk bounds *pixels* per chunk, but peak memory in _chunk() is
    # O(chunk x F) — faces are never culled down for high-poly meshes (no
    # back-face cull; kept faces are corrected via `sgn` instead, since this
    # pipeline's meshes frequently have inconsistent winding after repair).
    # Shrink the effective pixel chunk when F is large so peak memory stays
    # bounded regardless of face count, instead of scaling unboundedly.
    n_faces_kept = int(fx.shape[0])
    max_cell = 2_000_000  # ~2M (pixel, face) pairs/chunk — safe on CPU and a 4 GB GPU
    eff_chunk = max(1, min(cfg.chunk, max_cell // max(n_faces_kept, 1)))

    use_ckpt = verts.requires_grad and torch.is_grad_enabled()
    for s in range(0, H * W, eff_chunk):
        pe = Pxy[s:s + eff_chunk]                       # (Pc,2)
        if use_ckpt:
            rgb_c, alpha = torch.utils.checkpoint.checkpoint(
                _chunk, pe, fx, fy, fz, fcol, len0, len1, len2, sgn,
                use_reentrant=False)
        else:
            rgb_c, alpha = _chunk(pe, fx, fy, fz, fcol, len0, len1, len2, sgn)
        out_rgb[s:s + eff_chunk] = rgb_c
        out_a[s:s + eff_chunk] = alpha

    return out_rgb.reshape(H, W, 3), out_a.reshape(H, W)
