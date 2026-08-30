"""Pre-download the Shap-E model weights once and keep them in the project.

The weights are fetched on first use by the generator, but a half-finished job
leaves a partial download. Run this once to fetch them cleanly into the
project-local cache so every later run loads instantly from disk -- no
re-download, works offline afterwards.

Files fetched into ``shap_e_model_cache/`` (override with SHAP_E_CACHE):
  * transmitter.pt          (~1.8 GB)  latent -> mesh decoder
  * image_cond.pt           (~1.3 GB)  image -> 3D-latent diffusion (image300M)
  * transmitter / image300M / diffusion configs (small)
  * ViT-L-14.pt CLIP weights (~0.9 GB) are pulled by the image model on first
    generation; this script reports whether they are already present.

Run (TripoSR venv):
    TripoSR\\.venv-triposr\\Scripts\\python.exe scripts\\download_shape_e.py

ASCII-only output so it never crashes on the Windows cp1252 console.
"""

import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = os.environ.get("SHAP_E_CACHE") or str(_ROOT / "shap_e_model_cache")


def _mb(path: Path) -> float:
    return path.stat().st_size / 1024 ** 2 if path.exists() else 0.0


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    print(f"Shap-E cache: {CACHE_DIR}")

    from shap_e.models.download import fetch_file_cached, MODEL_PATHS, CONFIG_PATHS

    # Small config files first (instant).
    for name in ("transmitter", "image300M", "diffusion"):
        url = CONFIG_PATHS.get(name)
        if url:
            print(f"- config: {name} ...", flush=True)
            fetch_file_cached(url, cache_dir=CACHE_DIR, progress=True)

    # Large weight files (download once, ~3 GB total).
    for name in ("transmitter", "image300M"):
        url = MODEL_PATHS.get(name)
        if not url:
            continue
        t0 = time.perf_counter()
        print(f"- weights: {name}  ({url.split('/')[-1]}) ...", flush=True)
        fetch_file_cached(url, cache_dir=CACHE_DIR, progress=True)
        print(f"  done [{time.perf_counter() - t0:.1f}s]", flush=True)

    cache = Path(CACHE_DIR)
    expected = ["transmitter.pt", "image_cond.pt"]
    print("\nCache contents:")
    total = 0.0
    for f in sorted(cache.glob("*")):
        if f.is_file():
            total += _mb(f)
            print(f"  {f.name:28s} {_mb(f):8.1f} MB")
    vit = (cache / "ViT-L-14.pt").exists()
    print(f"\nTotal: {total / 1024:.2f} GB")
    missing = [m for m in expected if not (cache / m).exists()]
    if missing:
        print(f"WARNING: still missing {missing} -- re-run this script.")
        sys.exit(1)
    print("OK: transmitter.pt + image_cond.pt present." +
          (" CLIP ViT-L-14.pt cached." if vit else
           " (CLIP ViT-L-14.pt will download on the first generation.)"))
    print("Future generations load from here -- no re-download.")


if __name__ == "__main__":
    main()
