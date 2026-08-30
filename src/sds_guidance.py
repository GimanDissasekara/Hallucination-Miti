"""Score Distillation Sampling (SDS) guidance via a frozen Stable Diffusion 1.5
teacher — the "real" distillation half of the correction loop.

Where this sits relative to ``clip_guidance.py``
--------------------------------------------------
``ClipGuidedOptimizer`` pulls a render toward matching *this specific input
photo* (a targeted, weak signal — measured similarity margin ~0.04 on real
data, see ``ImageReferenceDetector``'s docstring). This module instead uses a
diffusion model's *learned prior over what real objects look like* to pull a
render toward the general manifold of plausible, coherent geometry/shading —
independent of any one photo. The two are complementary: CLIP says "closer to
this photo", SDS says "more like a real thing".

Not full image-conditioned SDS: image-conditioned teachers (Zero-1-to-3) need
a non-standard UNet (extra pose/image conditioning channels) with no native
pipeline in the installed diffusers version. This uses a **fixed, generic text
prompt** instead — a deliberate, documented scope reduction, not an oversight.

The core trick (why this needs no backward pass through the UNet)
-------------------------------------------------------------------
Score Distillation Sampling never trains the diffusion model — the whole
point is that the teacher's ~860M-parameter UNet only ever runs
``forward()`` under ``torch.no_grad()``. The "loss" fed to ``.backward()`` is
a constructed stand-in whose gradient *by construction* equals the SDS
update; see :meth:`SDSTeacher.sds_loss`.

VRAM discipline (4 GB card)
----------------------------
* UNet + VAE loaded once, frozen (``requires_grad_(False)``), fp16 on CUDA.
* The text encoder/tokenizer are used exactly once at load time (the prompt
  is fixed) then deleted — no reason to keep ~250 MB resident for a value
  that never changes.
* :func:`get_sds_teacher` refuses to load at all if free VRAM is below
  ``min_free_gb`` — this GPU is frequently near-full from unrelated desktop
  processes (measured: 3.79/4.096 GB already in use with nothing of ours
  running), and a failed load is far better than a driver-level OOM crash.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

DEFAULT_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEFAULT_PROMPT = "a high quality photo of a real object, studio lighting, sharp focus, detailed"
DEFAULT_NEGATIVE_PROMPT = "blurry, low quality, distorted, deformed, noisy"


class SDSTeacher:
    """Frozen SD1.5 VAE + UNet + fixed CFG text embeddings."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        prompt: str = DEFAULT_PROMPT,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        device: str = "cuda",
        dtype=None,
    ) -> None:
        import torch
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        self.torch = torch
        self.device = device
        self.dtype = dtype or (torch.float16 if device == "cuda" else torch.float32)

        self.vae = AutoencoderKL.from_pretrained(
            model_name, subfolder="vae", torch_dtype=self.dtype
        ).to(device)
        self.unet = UNet2DConditionModel.from_pretrained(
            model_name, subfolder="unet", torch_dtype=self.dtype
        ).to(device)
        self.scheduler = DDPMScheduler.from_pretrained(model_name, subfolder="scheduler")
        self.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)

        # Text encoder is only needed once, to bake the fixed CFG embeddings —
        # then it's freed. The prompt never changes during optimization.
        tokenizer = CLIPTokenizer.from_pretrained(model_name, subfolder="tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(
            model_name, subfolder="text_encoder", torch_dtype=self.dtype
        ).to(device)
        text_encoder.eval()
        with torch.no_grad():
            def _embed(text: str):
                tokens = tokenizer(
                    text, padding="max_length", max_length=tokenizer.model_max_length,
                    truncation=True, return_tensors="pt",
                ).input_ids.to(device)
                return text_encoder(tokens)[0]

            uncond = _embed(negative_prompt)
            cond = _embed(prompt)
        # (2, seq, dim): index 0 = unconditional, 1 = conditional (CFG order).
        self.text_embeddings = torch.cat([uncond, cond], dim=0)

        del text_encoder, tokenizer
        if device == "cuda":
            torch.cuda.empty_cache()

        self.vae.eval()
        self.unet.eval()
        for p in self.vae.parameters():
            p.requires_grad_(False)
        for p in self.unet.parameters():
            p.requires_grad_(False)

        self.vae_scale = float(self.vae.config.scaling_factor)
        self.vae_input_size = 512  # SD1.5's trained resolution; the UNet is out-of-distribution well below this

    def encode_to_latent(self, image_hw3):
        """Differentiable ``(H, W, 3)`` float image in ``[0, 1]`` -> SD latent
        ``(1, 4, 64, 64)``. Gradients flow straight through to the caller's
        image tensor (and from there, through the renderer, to vertices)."""
        torch = self.torch
        x = image_hw3.permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)
        x = torch.nn.functional.interpolate(
            x, size=(self.vae_input_size, self.vae_input_size), mode="bilinear", align_corners=False
        )
        x = x.to(self.dtype) * 2.0 - 1.0  # [0,1] -> [-1,1], VAE's expected range
        posterior = self.vae.encode(x).latent_dist
        return posterior.mode() * self.vae_scale  # mode(), not sample(): one less stochastic term in an already-noisy gradient

    def sds_loss(self, latents, guidance_scale: float = 7.5,
                 min_t_frac: float = 0.02, max_t_frac: float = 0.98):
        """Return a scalar whose ``.backward()`` yields exactly the SDS
        gradient at ``latents`` — the "fake loss" trick from DreamFusion:
        ``d(0.5 * MSE(latents, (latents - grad).detach())) / d(latents) == grad``,
        so a normal ``loss.backward()`` injects ``grad`` without ever needing
        the UNet's own backward pass.
        """
        torch = self.torch
        num_train_timesteps = self.scheduler.config.num_train_timesteps
        t_lo = max(1, int(min_t_frac * num_train_timesteps))
        t_hi = max(t_lo + 1, int(max_t_frac * num_train_timesteps))
        t = torch.randint(t_lo, t_hi, (1,), device=self.device, dtype=torch.long)

        noise = torch.randn_like(latents)
        latents_noisy = self.scheduler.add_noise(latents, noise, t)

        with torch.no_grad():
            latent_in = torch.cat([latents_noisy] * 2).to(self.dtype)
            t_in = torch.cat([t] * 2)
            noise_pred = self.unet(latent_in, t_in, encoder_hidden_states=self.text_embeddings).sample
            noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

        w = (1.0 - self.alphas_cumprod[t]).view(-1, 1, 1, 1).to(latents.dtype)
        grad = w * (noise_pred.to(latents.dtype) - noise)
        grad = torch.nan_to_num(grad)

        target = (latents - grad).detach()
        return 0.5 * torch.nn.functional.mse_loss(latents, target, reduction="sum") / latents.shape[0]


_TEACHER: Optional[SDSTeacher] = None
_TEACHER_FAILED = False


def get_sds_teacher(min_free_gb: float = 2.0, **kwargs) -> Optional[SDSTeacher]:
    """Lazily load and cache a process-wide :class:`SDSTeacher`.

    Returns ``None`` (never raises) if CUDA/diffusers aren't available, or if
    free VRAM is under ``min_free_gb`` — measured feasibility (memory note
    ``sds-refinement-direction``) needs ~1.8-2.1 GB resident; refusing to even
    attempt the load below that is safer than racing a driver-level OOM.
    """
    global _TEACHER, _TEACHER_FAILED
    if _TEACHER is not None:
        return _TEACHER
    if _TEACHER_FAILED:
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            _TEACHER_FAILED = True
            return None
        free_bytes, _total = torch.cuda.mem_get_info()
        free_gb = free_bytes / 1e9
        if free_gb < min_free_gb:
            import logging
            logging.getLogger(__name__).warning(
                "SDS teacher not loaded: %.2f GB free VRAM < %.2f GB required "
                "(GPU is likely shared with other processes).", free_gb, min_free_gb,
            )
            _TEACHER_FAILED = True
            return None
        _TEACHER = SDSTeacher(**kwargs)
    except Exception:
        _TEACHER_FAILED = True
        return None
    return _TEACHER
