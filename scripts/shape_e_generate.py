"""Generate hallucinated 3D meshes from images using OpenAI Shap-E (MIT).

Drop-in replacement for ``triposr_generate.py``: same I/O contract, so the AGD
detect→correct pipeline and the live app need no changes — only the generated
``.obj`` files differ. Shap-E is fully MIT-licensed and light enough to run on a
4 GB GPU (or CPU), which is why it suits a local single-card setup.

Output: ``<MESH_DIR>/<stem>_shape.obj`` (one mesh per input image).

Install (into the TripoSR venv, which already has torch):
    TripoSR\\.venv-triposr\\Scripts\\pip install git+https://github.com/openai/shap-e.git

Usage:
    TripoSR\\.venv-triposr\\Scripts\\python.exe scripts\\shape_e_generate.py ^
        --images triposr_inputs\\CAr.jpg --output generated_meshes
"""

import argparse
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

# Windows consoles default to cp1252, which cannot encode the status glyphs used
# below. Left unset, a print() inside an except-block raises UnicodeEncodeError
# and destroys the very recovery path it was reporting on — the CUDA-OOM ->  CPU
# fallback died exactly this way, killing the run with exit 1 instead of falling
# back. errors="replace" keeps output flowing for any glyph the console lacks.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # non-TextIO stream (pipe already wrapped)
        pass

# Shap-E's STF renderer probes for PyTorch3D on every decode and warns before
# falling back to its native renderer. PyTorch3D ships no Windows wheels, and
# the fallback's only limitation (no full gradients) is irrelevant here — all
# decoding runs under torch.no_grad(). Silence both warnings so they don't
# clutter the app's live progress stream.
warnings.filterwarnings("ignore", message=r"exception rendering with PyTorch3D")
warnings.filterwarnings("ignore", message=r"falling back on native PyTorch renderer")

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))
from config_env import get_path  # noqa: E402

# Where Shap-E weights are kept. Absolute + cwd-independent so the same cache is
# reused whether the script is launched from the CLI or the backend server.
# Override with the SHAP_E_CACHE env var. Downloaded once (~2.1 GB), then reused.
CACHE_DIR = os.environ.get("SHAP_E_CACHE") or str(_ROOT / "shap_e_model_cache")

# The one interpreter on this machine known to have CUDA-enabled torch. Launching
# the generator with any other Python (system, server venv) silently falls back
# to CPU — a ~10-min run instead of ~30-60 s. The GPU guard below hops here.
CUDA_VENV_PY = _ROOT / "TripoSR" / ".venv-triposr" / "Scripts" / "python.exe"


def _gpu_physically_present() -> bool:
    """True if nvidia-smi reports a GPU, independent of torch's CUDA build.

    Lets us distinguish "this Python's torch is CPU-only" (a fixable launcher
    mistake) from "there is genuinely no GPU here" (CPU is the only option).
    """
    import shutil
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        out = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=10)
        return out.returncode == 0 and "GPU" in out.stdout
    except Exception:
        return False


def _ensure_gpu_or_explain(allow_cpu: bool) -> None:
    """Guarantee we run on the GPU, or fail loudly — never a silent CPU crawl.

    If this interpreter can't actually run Shap-E, relaunch the exact same
    command once under the known CUDA/Shap-E venv (``CUDA_VENV_PY``). If it
    still can't — and a GPU is physically present — abort with instructions
    rather than grinding on CPU for ~10 min. ``--allow-cpu`` (or no GPU at
    all) permits the CPU path.
    """
    try:
        import torch
        import shap_e  # noqa: F401 — only installed in the TripoSR venv
        has_cuda = torch.cuda.is_available()
    except ImportError:
        # shap_e itself missing is the real signal now that the root venv
        # also has CUDA torch (for CLIP/SDS) — CUDA availability alone no
        # longer tells the two venvs apart. See [[env-split-self-contained]].
        has_cuda = False
    except Exception:
        has_cuda = False  # torch missing/broken in this Python — treat as no CUDA
    if has_cuda:
        return  # normal path (server / venv launch): zero overhead

    already_reexeced = os.environ.get("SHAPE_E_GPU_REEXEC") == "1"
    under_cuda_venv = (
        CUDA_VENV_PY.exists()
        and Path(sys.executable).resolve() == CUDA_VENV_PY.resolve()
    )

    # 1) Wrong Python — relaunch once under the CUDA venv and mirror its exit code.
    if not already_reexeced and CUDA_VENV_PY.exists() and not under_cuda_venv:
        print(f"[gpu-guard] This Python has no CUDA torch:\n"
              f"            {sys.executable}\n"
              f"            Relaunching under the CUDA venv:\n"
              f"            {CUDA_VENV_PY}", flush=True)
        env = dict(os.environ, SHAPE_E_GPU_REEXEC="1")
        proc = subprocess.run(
            [str(CUDA_VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]],
            env=env,
        )
        sys.exit(proc.returncode)

    # 2) Already under the venv (or none to hop to) but still no CUDA.
    if _gpu_physically_present():
        msg = ("[gpu-guard] A GPU is present (nvidia-smi) but this Python's torch "
               "cannot use CUDA — this run would fall back to CPU (~10+ min).")
        if allow_cpu:
            print(msg + " Continuing on CPU (--allow-cpu given).", flush=True)
        else:
            sys.exit(msg + "\n            Fix: launch with the CUDA venv\n"
                     f"            {CUDA_VENV_PY}\n"
                     "            or pass --allow-cpu to force the slow CPU path.")
    else:
        print("[gpu-guard] No GPU detected on this machine — running on CPU.",
              flush=True)


def _sample_one(image, models, diffusion, device, karras_steps, guidance_scale,
                seed=None):
    """Image → Shap-E latent. Wrapped so we can retry on CPU if the GPU OOMs.

    ``seed`` makes the sample reproducible AND re-rollable: the quality gate in
    the server regenerates with a different seed when a sample comes out badly
    hallucinated, which is far cheaper and more reliable than trying to repair
    an unusable mesh.
    """
    import torch
    from shap_e.diffusion.sample import sample_latents

    if seed is not None:
        torch.manual_seed(int(seed))
        if device == "cuda":
            torch.cuda.manual_seed_all(int(seed))

    use_fp16 = device == "cuda"
    with torch.no_grad():
        latents = sample_latents(
            batch_size=1,
            model=models["image300M"],
            diffusion=diffusion,
            guidance_scale=guidance_scale,
            model_kwargs=dict(images=[image]),
            progress=True,
            clip_denoised=True,
            use_fp16=use_fp16,
            use_karras=True,
            karras_steps=int(karras_steps),
            sigma_min=1e-3,
            sigma_max=160,
            s_churn=0,
            # sample_latents calls device.type, so it needs a torch.device, not
            # the bare "cuda"/"cpu" string we carry elsewhere (for load_model /
            # the use_fp16 check, both of which accept the string fine).
            device=torch.device(device),
        )
    return latents[0]


def _decode_clean_mesh(xm, latent):
    """Decode a latent into a WATERTIGHT OUTER-SHELL mesh, dissolving internal
    structure (nested shells, buried floaters, hollow-interior walls).

    Why this exists: Shap-E decodes the latent into a signed-distance grid
    (convention here: inside > 0) and then marching-cubes *every* zero crossing —
    including internal ones. That is exactly the internal geometry no external
    view can ever see, so the downstream detect→correct loop (which is entirely
    view-based) is blind to it and can never remove it.

    The field is a proper implicit function, so we use it directly: pull the same
    SDF grid Shap-E computes (via the renderer's cache), flood-fill the exterior
    air inward from the grid boundary, then force every cell NOT reachable from
    outside to "inside". That fills interior cavities and collapses internal
    shells, leaving the true outer surface as the only zero crossing. Its original
    SDF magnitude is preserved so it stays smooth, and re-running Shap-E's own
    marching cubes keeps the mesh in the identical coordinate frame.
    """
    import numpy as np
    import torch
    from scipy import ndimage
    from shap_e.util.collections import AttrDict
    from shap_e.util.notebooks import create_pan_cameras
    from shap_e.rendering.mc import marching_cubes
    from shap_e.models.transmitter.base import Transmitter

    encoder = xm.encoder if isinstance(xm, Transmitter) else xm
    cache = AttrDict()
    with torch.no_grad():
        # Same STF render decode_latent_mesh does, but with a cache so we can pull
        # out the padded SDF grid (options.cache.fields) it computes internally.
        xm.renderer.render_views(
            AttrDict(cameras=create_pan_cameras(2, latent.device)),
            params=encoder.bottleneck_to_params(latent[None]),
            options=AttrDict(rendering_mode="stf", render_with_direction=False,
                             cache=cache),
        )

    field = cache.fields[0]                        # (G+2, G+2, G+2), inside > 0
    sdf = field.detach().float().cpu().numpy()

    # Flood-fill exterior air from the padded boundary (6-connectivity). Cells at
    # or below the surface level are air candidates; only those connected to the
    # grid border are the *true* exterior.
    labels, _ = ndimage.label(sdf <= 0.0)
    border = np.concatenate([
        labels[0].ravel(), labels[-1].ravel(),
        labels[:, 0].ravel(), labels[:, -1].ravel(),
        labels[:, :, 0].ravel(), labels[:, :, -1].ravel(),
    ])
    exterior_labels = np.unique(border)
    exterior = np.isin(labels, exterior_labels[exterior_labels != 0])

    # Reclassify sign by connectivity, keeping magnitude: everything not reachable
    # from outside becomes solid (inside), so internal shells/cavities vanish and
    # only the outer surface remains a zero crossing.
    clean = np.abs(sdf)
    clean[exterior] = -clean[exterior]

    vol = xm.renderer.volume
    clean_t = torch.from_numpy(clean).to(device=field.device, dtype=field.dtype)
    mesh = marching_cubes(clean_t, vol.bbox_min, vol.bbox_max - vol.bbox_min)
    return mesh.tri_mesh()


def generate(image_paths, output_dir: Path, karras_steps: int = 64,
             guidance_scale: float = 3.0, clean_interior: bool = True,
             seed=None):
    import torch
    from PIL import Image
    from shap_e.models.download import load_model, load_config
    from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
    from shap_e.util.notebooks import decode_latent_mesh

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"Device: cuda  ({name}, {vram:.1f} GB VRAM)")
    else:
        print("Device: cpu   (no CUDA torch — generation will be slower)")

    if device == "cuda":
        # TF32 matmuls: free speedup on Ampere (RTX 2050 = sm_86), no quality cost.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    os.makedirs(CACHE_DIR, exist_ok=True)
    print(f"Loading Shap-E models (image300M + transmitter; cached in {CACHE_DIR})...")
    # image300M is the only model used during the long 64-step sample. On a 4 GB
    # card, also holding the transmitter (~1.8 GB) there saturates VRAM and spills
    # into shared system RAM (~10x slower — the real cause of ~8 s/step). The
    # transmitter is only needed to DECODE the latent afterwards, so on the GPU
    # path we don't keep it resident during sampling; it's loaded lazily at decode
    # time (see the loop). CPU-only runs load it once up front.
    keep_lean = device == "cuda"
    image_model = load_model("image300M", device=device, cache_dir=CACHE_DIR)
    diffusion = diffusion_from_config(load_config("diffusion", cache_dir=CACHE_DIR))
    xm = None if keep_lean else load_model("transmitter", device=device, cache_dir=CACHE_DIR)

    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for img_path in image_paths:
        img_path = Path(img_path)
        print(f"\nProcessing: {img_path.name}")
        t0 = time.perf_counter()

        # Load via PIL directly. shap_e.util.image_util.load_image routes through
        # blobfile, which rejects Windows drive-letter paths (e.g. "D:\\...")
        # with "Unrecognized path". Opening with PIL avoids that entirely.
        image = Image.open(img_path).convert("RGB")

        try:
            latent = _sample_one(image, {"image300M": image_model}, diffusion,
                                 device, karras_steps, guidance_scale, seed=seed)
        except RuntimeError as e:
            if device == "cuda" and "out of memory" in str(e).lower():
                # Pure ASCII deliberately: this line runs inside the OOM handler,
                # so it must not be able to raise on any console codepage.
                print("  [warn] CUDA out of memory - falling back to CPU for the rest of this run.")
                torch.cuda.empty_cache()
                device = "cpu"
                keep_lean = False
                image_model = load_model("image300M", device=device, cache_dir=CACHE_DIR)
                xm = None  # (re)loaded on CPU just below
                latent = _sample_one(image, {"image300M": image_model}, diffusion,
                                     device, karras_steps, guidance_scale, seed=seed)
            else:
                raise

        # Decode with the transmitter. Load it now (not before sampling) so it
        # never occupies VRAM during the loop. load_model() places every tensor
        # on `device` correctly — a plain .to() can leave some transmitter params
        # on the CPU and crash the decoder with a device mismatch.
        if xm is None:
            xm = load_model("transmitter", device=device, cache_dir=CACHE_DIR)
        if clean_interior:
            # SDF-based re-extraction: outer watertight shell only, no interior.
            try:
                tri = _decode_clean_mesh(xm, latent)
            except Exception as exc:
                print(f"  [warn] interior-clean decode failed ({exc}); using raw decode.")
                tri = decode_latent_mesh(xm, latent).tri_mesh()
        else:
            tri = decode_latent_mesh(xm, latent).tri_mesh()
        # For a multi-image batch on the GPU, free the transmitter again so the
        # next image samples with the full VRAM headroom restored.
        if keep_lean and len(image_paths) > 1:
            del xm
            xm = None
            torch.cuda.empty_cache()
        out_path = output_dir / f"{img_path.stem}_shape.obj"
        with open(out_path, "w") as f:
            tri.write_obj(f)

        elapsed = time.perf_counter() - t0
        verts = len(tri.verts)
        faces = len(tri.faces)
        print(f"  Saved: {out_path.name}  ({verts:,} verts, {faces:,} faces)  [{elapsed:.1f}s]")
        results.append(str(out_path))

    print(f"\nGenerated {len(results)} meshes in {output_dir}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Generate 3D meshes with Shap-E (MIT)")
    parser.add_argument("--images", default=None,
                        help="Folder of input images or single image path "
                             "(default: IMAGE_INPUT_DIR from .env)")
    parser.add_argument("--output", default=None,
                        help="Output folder for generated meshes (default: MESH_DIR from .env)")
    parser.add_argument("--karras-steps", type=int, default=64,
                        help="Diffusion sampling steps (higher = better/slower)")
    parser.add_argument("--guidance-scale", type=float, default=3.0,
                        help="Image conditioning strength")
    parser.add_argument("--seed", type=int, default=None,
                        help="Sampling seed. Fixed seed = reproducible mesh; "
                             "changing it re-rolls the generation, which is how "
                             "the server's quality gate retries a bad sample.")
    parser.add_argument("--allow-cpu", action="store_true",
                        help="Permit the slow CPU path when no CUDA torch is "
                             "available (otherwise the run aborts if a GPU is "
                             "present but unusable, to avoid a silent ~10-min run)")
    parser.add_argument("--no-clean-interior", action="store_true",
                        help="Disable SDF-based interior cleanup (keep Shap-E's "
                             "raw marching-cubes mesh, internal shells and all). "
                             "By default the decoder re-extracts a single "
                             "watertight outer shell from the SDF field.")
    # Accepted for CLI parity with triposr_generate.py (ignored by Shap-E).
    parser.add_argument("--resolution", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--no-remove-bg", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--chunk-size", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    # Guarantee the GPU path (or a deliberate CPU one) before loading anything.
    _ensure_gpu_or_explain(args.allow_cpu)

    images_arg = args.images if args.images else str(get_path("IMAGE_INPUT_DIR"))
    output_arg = args.output if args.output else str(get_path("MESH_DIR"))
    print(f"Input images dir: {images_arg}")
    print(f"Output mesh dir:  {output_arg}")

    img_arg = Path(images_arg)
    if img_arg.is_file():
        image_paths = [img_arg]
    elif img_arg.is_dir():
        image_paths = (sorted(img_arg.glob("*.png")) + sorted(img_arg.glob("*.jpg"))
                       + sorted(img_arg.glob("*.jpeg")))
    else:
        image_paths = []

    if not image_paths:
        sys.exit("No input images found.")

    generate(image_paths, Path(output_arg), args.karras_steps, args.guidance_scale,
             clean_interior=not args.no_clean_interior, seed=args.seed)


if __name__ == "__main__":
    main()
