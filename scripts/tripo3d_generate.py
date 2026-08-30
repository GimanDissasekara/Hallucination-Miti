"""Generate 3D meshes from images using the **Tripo3D online API** (image_to_model).

Drop-in generator that mirrors the I/O contract of ``shape_e_generate.py`` /
``triposr_generate.py`` (same ``--images`` / ``--output`` flags, writes an
``.obj`` into the output dir), so the AGD detect→correct loop and the live app
treat it exactly like the local generators — only the geometry source differs.

Unlike the local generators this needs **no GPU and no torch**: it just calls the
Tripo3D REST API, downloads the resulting GLB, and converts it to OBJ with
trimesh. It therefore runs in the backend's own venv (which has ``requests`` +
``trimesh``), not the TripoSR/CUDA venv.

Flow (Tripo v2 openapi):
    POST /upload            (multipart 'file')      -> data.image_token
    POST /task              (type=image_to_model)   -> data.task_id
    GET  /task/{task_id}    (poll)                  -> status/progress, output.model

Auth: ``Tripo3D_API_KEY`` is read from the repo-root ``.env`` (never printed).

Usage:
    .venv\\Scripts\\python.exe scripts\\tripo3d_generate.py ^
        --images triposr_inputs\\CAr.jpg --output generated_meshes
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))
from config_env import get_path, load_env  # noqa: E402

import requests  # noqa: E402
import trimesh   # noqa: E402

BASE = "https://api.tripo3d.ai/v2/openapi"
# Tripo image_to_model statuses. Anything not running/queued and not "success"
# is treated as terminal failure.
_DONE = {"success"}
_FAIL = {"failed", "cancelled", "banned", "expired", "unknown"}
_EXT_TO_TYPE = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".webp": "webp", ".bmp": "bmp"}


def _api_key() -> str:
    key = load_env().get("Tripo3D_API_KEY") or load_env().get("TRIPO3D_API_KEY")
    if not key:
        sys.exit("Tripo3D_API_KEY not found in .env (or environment).")
    return key


def _json_or_raise(r: "requests.Response", what: str) -> dict:
    """Parse a Tripo3D response, raising the API's own message on error.

    Tripo returns ``{"code": 0, "data": {...}}`` on success and a non-zero code
    with ``message``/``suggestion`` on failure (e.g. code 2010 = out of credit).
    Surfacing that beats a bare ``raise_for_status`` traceback.
    """
    try:
        j = r.json()
    except ValueError:
        raise RuntimeError(f"{what} failed: HTTP {r.status_code}, non-JSON body: {r.text[:160]}")
    if r.status_code != 200 or j.get("code", 0) != 0:
        code = j.get("code")
        msg = j.get("message", "(no message)")
        sug = j.get("suggestion")
        raise RuntimeError(f"{what} failed (Tripo3D code {code}): {msg}"
                           + (f" | {sug}" if sug else ""))
    return j


def _upload_image(sess: requests.Session, img: Path) -> tuple[str, str]:
    """Upload one image, return (image_token, file_type)."""
    ftype = _EXT_TO_TYPE.get(img.suffix.lower(), "png")
    mime = f"image/{'jpeg' if ftype == 'jpeg' else ftype}"
    with open(img, "rb") as f:
        r = sess.post(f"{BASE}/upload", files={"file": (img.name, f, mime)}, timeout=120)
    j = _json_or_raise(r, "image upload")
    token = j["data"].get("image_token") or j["data"].get("file_token")
    if not token:
        raise RuntimeError(f"no image_token in upload response: {j['data'].keys()}")
    return token, ftype


def _create_task(sess: requests.Session, token: str, ftype: str,
                 face_limit: int, texture: bool, pbr: bool,
                 model_version: str | None) -> str:
    body = {
        "type": "image_to_model",
        "file": {"type": ftype, "file_token": token},
        "face_limit": int(face_limit),
        "texture": bool(texture),
        "pbr": bool(pbr),
    }
    if model_version:
        body["model_version"] = model_version
    r = sess.post(f"{BASE}/task", json=body, timeout=60)
    j = _json_or_raise(r, "task creation")
    return j["data"]["task_id"]


def _poll(sess: requests.Session, task_id: str, timeout_s: int = 600) -> dict:
    """Poll until terminal; print progress. Returns the task 'data' on success."""
    t0 = time.perf_counter()
    last = -1
    while True:
        r = sess.get(f"{BASE}/task/{task_id}", timeout=60)
        data = _json_or_raise(r, "task status")["data"]
        status = data.get("status", "unknown")
        prog = int(data.get("progress", 0) or 0)
        if prog != last:
            print(f"  Tripo3D: {status} ... {prog}%", flush=True)
            last = prog
        if status in _DONE:
            return data
        if status in _FAIL:
            raise RuntimeError(f"Tripo3D task {task_id} ended: {status}")
        if time.perf_counter() - t0 > timeout_s:
            raise RuntimeError(f"Tripo3D task {task_id} timed out after {timeout_s}s")
        time.sleep(2.5)


def _model_url(out: dict) -> str:
    for key in ("pbr_model", "model", "base_model"):
        url = out.get(key)
        if isinstance(url, dict):          # some versions nest {"url": ...}
            url = url.get("url")
        if url:
            return url
    raise RuntimeError(f"no model URL in task output (keys: {list(out)})")


def _download_and_convert(sess: requests.Session, url: str, out_obj: Path) -> trimesh.Trimesh:
    raw = out_obj.with_suffix(".glb")
    with sess.get(url, timeout=300, stream=True) as r:
        r.raise_for_status()
        with open(raw, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                f.write(chunk)
    mesh = trimesh.load(raw, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    mesh.export(out_obj)
    return mesh


def generate(image_paths, output_dir: Path, face_limit: int = 10000,
             texture: bool = True, pbr: bool = True, model_version: str | None = None):
    output_dir.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()
    sess.headers.update({"Authorization": f"Bearer {_api_key()}"})

    results = []
    for img_path in image_paths:
        img_path = Path(img_path)
        print(f"\nProcessing: {img_path.name}", flush=True)
        t0 = time.perf_counter()

        print("  Tripo3D: uploading image...", flush=True)
        token, ftype = _upload_image(sess, img_path)
        print("  Tripo3D: creating image_to_model task...", flush=True)
        task_id = _create_task(sess, token, ftype, face_limit, texture, pbr, model_version)
        print(f"  Tripo3D: task {task_id} submitted", flush=True)
        data = _poll(sess, task_id)

        print("  Tripo3D: downloading model...", flush=True)
        out_obj = output_dir / f"{img_path.stem}_tripo.obj"
        mesh = _download_and_convert(sess, _model_url(data["output"]), out_obj)

        dt = time.perf_counter() - t0
        print(f"  Saved: {out_obj.name}  ({len(mesh.vertices):,} verts, "
              f"{len(mesh.faces):,} faces)  [{dt:.1f}s]", flush=True)
        results.append(str(out_obj))

    print(f"\nGenerated {len(results)} meshes in {output_dir}", flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description="Generate 3D meshes via the Tripo3D online API")
    p.add_argument("--images", default=None, help="Image file or folder (default: IMAGE_INPUT_DIR)")
    p.add_argument("--output", default=None, help="Output folder for .obj (default: MESH_DIR)")
    p.add_argument("--face-limit", type=int, default=10000, help="Target polygon budget")
    p.add_argument("--no-texture", action="store_true", help="Skip texture generation")
    p.add_argument("--no-pbr", action="store_true", help="Skip PBR materials")
    p.add_argument("--model-version", default=None, help="Override Tripo model version")
    # Accepted for CLI parity with the local generators (ignored here).
    p.add_argument("--resolution", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--no-remove-bg", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--chunk-size", type=int, default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    images_arg = args.images if args.images else str(get_path("IMAGE_INPUT_DIR"))
    output_arg = args.output if args.output else str(get_path("MESH_DIR"))
    print(f"Input images dir: {images_arg}")
    print(f"Output mesh dir:  {output_arg}")

    img_arg = Path(images_arg)
    if img_arg.is_file():
        image_paths = [img_arg]
    elif img_arg.is_dir():
        image_paths = (sorted(img_arg.glob("*.png")) + sorted(img_arg.glob("*.jpg"))
                       + sorted(img_arg.glob("*.jpeg")) + sorted(img_arg.glob("*.webp")))
    else:
        image_paths = []
    if not image_paths:
        sys.exit("No input images found.")

    try:
        generate(image_paths, Path(output_arg), args.face_limit,
                 not args.no_texture, not args.no_pbr, args.model_version)
    except RuntimeError as exc:
        # Clean one-line failure (e.g. out-of-credit) instead of a traceback —
        # this line is what the backend streams to the UI.
        sys.exit(f"Tripo3D generation failed: {exc}")


if __name__ == "__main__":
    main()
