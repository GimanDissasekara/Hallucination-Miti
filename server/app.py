"""Live AGD pipeline server.

Upload an image from the React frontend; this backend runs the full flow and
streams every stage back over Server-Sent Events so the UI can show detection
and correction happening *live*:

    image  →  generator (subprocess, shared CUDA venv)  →  load mesh
           →  improved correction loop (in-process: repair → render → detect
              → ground → refine, with periodic repair + adaptive schedule)
           →  corrected, hallucination-free mesh + metrics

Run (EXP_06 root venv, from repo root):
    .venv\\Scripts\\python.exe server\\app.py
    # → http://localhost:8000  (the Vite dev server proxies /api to it)
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import trimesh
from fastapi import FastAPI, Form, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

# ── Make src/ importable ────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
# server/ itself goes on the path too: running `python server/app.py` puts it
# there implicitly, but `uvicorn server.app:app` does not, and mesh_library is
# a sibling module.
for _p in (str(_SRC), str(_ROOT), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mesh_library  # noqa: E402  (needs the sys.path entry above)

from critic import CriticConfig, build_critic  # noqa: E402
from refinement.loop import RefinementLoopConfig, run_refinement_loop  # noqa: E402
from refinement.optimizers import (  # noqa: E402
    AnchoredLaplacianOptimizer,
    ClipGuidedOptimizer,
    CompositeOptimizer,
    SDSOptimizer,
)

# ── Paths ───────────────────────────────────────────────────────────────────
JOBS_DIR = _ROOT / "server" / "_jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
# Run library (generated_meshes/): the durable home for both meshes of every
# finished job. JOBS_DIR is scratch — git-ignored and wiped between sessions —
# so anything that is not copied out of it is lost on the next restart.
LIBRARY_DIR = mesh_library.LIBRARY_DIR
LIBRARY_DIR.mkdir(parents=True, exist_ok=True)

# Thesis figure capture: lets the running app save a screenshot straight into
# the LaTeX source tree, named to match a \figureneeded{} slot in the thesis,
# instead of a manual screenshot -> rename -> move round-trip. Dev-only tool;
# the slug allow-list below is what makes POST /api/thesis-figures/{slug} safe
# to expose with no auth — an unknown slug is rejected before any file I/O, so
# the endpoint can never be used to write outside this one directory.
THESIS_FIGURES_DIR = _ROOT / "thesis" / "latex" / "figures"
THESIS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
THESIS_FIGURE_SLUGS: Dict[str, str] = {
    "fig_1_1_defect_taxonomy": "Ch.1 — the four hallucination classes on real meshes",
    "fig_2_1_evolution_timeline": "Ch.2 — generative-3D timeline",
    "fig_3_1_spectral_signature": "Ch.3 — clean vs hallucinated spectral signature",
    "fig_4_1_pipeline": "Ch.4 — six-stage correction loop",
    "fig_4_2_grounding": "Ch.4 — projective grounding mechanism",
    "fig_5_1_architecture": "Ch.5 — top-level layered architecture",
    "fig_5_2_dataflow": "Ch.5 — end-to-end data flow (sequence diagram)",
    "fig_5_3_process": "Ch.5 — process / deployment architecture",
    "fig_6_1_application": "Ch.6 — the running web application",
    "fig_6_2_workflow": "Ch.6 — implemented pipeline workflow",
    "fig_7_1_gt_metrics": "Ch.7 — GT-recovery error metrics",
    "fig_7_2_gt_watertight": "Ch.7 — GT-recovery watertight/genus outcomes",
    "fig_7_3_generator_survey": "Ch.7 — cross-generator defect survey",
    "fig_7_4_eight_case": "Ch.7 — the generated '8' qualitative case",
}

# Learned GNN critic: use the trained checkpoint when present (env-overridable),
# otherwise fall back to the heuristic critic. Resolved once at import so a
# missing/broken checkpoint is reported at startup, not silently mid-job.
GNN_CHECKPOINT = Path(os.environ.get("AGD_GNN_CHECKPOINT", str(_ROOT / "gnn_critic.pt")))
USE_GNN_CRITIC = os.environ.get("AGD_USE_GNN", "1") != "0" and GNN_CHECKPOINT.exists()

GEN_PY = _ROOT / "TripoSR" / ".venv-triposr" / "Scripts" / "python.exe"  # shared CUDA venv (Shap-E only now; folder name is a historical leftover)
GEN_SCRIPTS = {
    "shape-e": _ROOT / "scripts" / "shape_e_generate.py",
    "tripo3d": _ROOT / "scripts" / "tripo3d_generate.py",   # online API (no GPU)
}
# Online generators run in this server's own venv (no torch/GPU) and skip the
# GPU lock. Local ones run in the shared CUDA venv under the GPU lock.
ONLINE_GENERATORS = {"tripo3d"}

# ── Optional VLM detector ───────────────────────────────────────────────────
# Off by default. The local GGUF path is ~1-2 min/view on CPU and has been
# measured returning a constant severity of 0.100 regardless of input, so it is
# a comparison point rather than a working detector. The Claude options are
# billed per call (a Claude Pro subscription does NOT cover API access) and are
# capped per job by VLM_MAX_API_CALLS.
LLAVA_GGUF = Path(os.environ.get(
    "AGD_LLAVA_GGUF", str(_ROOT / "llava_gguf_cache" / "ggml-mistral-q_4_k.gguf")))
VLM_CHOICES = ("off", "local", "claude-opus-5", "claude-sonnet-5", "claude-haiku-4-5")
VLM_MAX_API_CALLS = int(os.environ.get("AGD_VLM_MAX_API_CALLS", "60"))

# ── Generation quality gate ─────────────────────────────────────────────────
# The refinement loop can clean up a mesh; it cannot rescue one. Vertex
# smoothing does not change topology, and even volumetric re-extraction only
# rebuilds the shape that is actually there — if the sample came out as a blob
# that does not resemble the photo, no amount of refinement makes it resemble
# the photo. Re-rolling the diffusion sample with a different seed is both
# cheaper and far more likely to help than refining garbage, so a sample that
# scores worse than GATE_MAX_SCORE is discarded and regenerated.
# Only local generators are gated: Tripo3D has no seed to re-roll and each
# online call costs account credits.
GATE_ENABLED = os.environ.get("AGD_GEN_GATE", "1") != "0"
# 0.45 sits above "damaged but repairable" and below "not worth refining" on the
# synthetic calibration series in `_gate_score` — a box with 12% of its faces
# removed plus floaters scores 0.38 and is kept (the repair stage handles that),
# while 25% removed scores 0.49 and is re-rolled.
GATE_MAX_SCORE = float(os.environ.get("AGD_GEN_GATE_SCORE", "0.45"))
GATE_MAX_ATTEMPTS = int(os.environ.get("AGD_GEN_GATE_ATTEMPTS", "3"))


def _tripo_key_present() -> bool:
    try:
        from config_env import load_env
        v = load_env()
        return bool(v.get("Tripo3D_API_KEY") or v.get("TRIPO3D_API_KEY"))
    except Exception:
        return False


def _anthropic_key_present() -> bool:
    """Whether the optional API VLM backend can run. Same env-then-.env
    precedence as the Tripo3D key."""
    try:
        from lmm_detector_api import api_key_present
        return api_key_present()
    except Exception:
        return False


ALLOWED_IMG = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


# ── Job model ───────────────────────────────────────────────────────────────
@dataclass
class Job:
    id: str
    name: str
    dir: Path
    status: str = "queued"          # queued | running | done | error
    events: List[dict] = field(default_factory=list)
    record: Optional[dict] = None
    original_mesh: Optional[Path] = None
    corrected_mesh: Optional[Path] = None
    opts: dict = field(default_factory=dict)   # generator + loop settings, for the library record
    stats: dict = field(default_factory=dict)  # vert/face counts of both meshes
    seconds: Optional[float] = None
    library_id: Optional[str] = None           # set once archived into generated_meshes/
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def append(self, event: dict) -> None:
        event.setdefault("t", round(time.time(), 3))
        with self._lock:
            self.events.append(event)


JOBS: Dict[str, Job] = {}

# Serialize GPU generation: on a small card (e.g. 4 GB RTX 2050) two concurrent
# image→3D runs each need ~2.7 GB and thrash via memory paging, so neither
# finishes. This lock makes jobs queue for the GPU instead of competing.
GEN_LOCK = threading.Lock()


# ── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(title="AGD Live Pipeline")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "gen_venv_available": GEN_PY.exists(),
        "generators": sorted(GEN_SCRIPTS.keys()),
        "tripo3d_configured": _tripo_key_present(),
        "vlm_choices": list(VLM_CHOICES),
        "vlm_local_available": LLAVA_GGUF.exists(),
        "vlm_api_configured": _anthropic_key_present(),
        "vlm_max_api_calls": VLM_MAX_API_CALLS,
        "jobs": len(JOBS),
        "library_dir": str(LIBRARY_DIR),
    }


@app.get("/api/thesis-figures")
def list_thesis_figures():
    """Every known thesis figure slot, whether it already has a saved image,
    and (if so) its size/mtime — lets the frontend warn before overwriting."""
    out = {}
    for slug, label in THESIS_FIGURE_SLUGS.items():
        p = THESIS_FIGURES_DIR / f"{slug}.png"
        out[slug] = {
            "label": label,
            "exists": p.exists(),
            "bytes": p.stat().st_size if p.exists() else None,
            "modified": p.stat().st_mtime if p.exists() else None,
        }
    return {"dir": str(THESIS_FIGURES_DIR), "figures": out}


class SaveFigureRequest(BaseModel):
    image: str   # data: URL, e.g. "data:image/png;base64,...."


@app.post("/api/thesis-figures/{slug}")
def save_thesis_figure(slug: str, body: SaveFigureRequest):
    if slug not in THESIS_FIGURE_SLUGS:
        raise HTTPException(404, f"Unknown figure slot '{slug}'. Known: {sorted(THESIS_FIGURE_SLUGS)}")

    raw = body.image
    if "," in raw and raw.strip().startswith("data:"):
        raw = raw.split(",", 1)[1]   # strip the "data:image/png;base64," prefix
    try:
        data = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(400, f"Image is not valid base64: {exc}")
    if len(data) < 100:
        raise HTTPException(400, "Decoded image is implausibly small — capture likely failed")
    if len(data) > 25 * 1024 * 1024:
        raise HTTPException(400, "Image exceeds 25 MB — refusing to save")
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise HTTPException(400, "Only PNG captures are accepted (expected a PNG file signature)")

    dest = THESIS_FIGURES_DIR / f"{slug}.png"
    existed = dest.exists()
    dest.write_bytes(data)
    return {"ok": True, "slug": slug, "path": str(dest), "bytes": len(data), "replaced": existed}


# ── Run library (generated_meshes/) ─────────────────────────────────────────
# Replaces the old static frontend/public/outputs/manifest.json, which was
# written once by the batch CLI and never updated by the live server — so runs
# made through the app were invisible in the UI's "previous runs" list.


@app.get("/api/library")
def library_list(archive: bool = True):
    """Every saved run, newest first. ``archive=false`` hides the read-only
    pre-library results (see mesh_library._archive_runs)."""
    runs = mesh_library.list_runs(include_archive=archive)
    return {
        "dir": str(LIBRARY_DIR),
        "count": len(runs),
        "saved": sum(1 for r in runs if r.get("source") == "run"),
        "archived": sum(1 for r in runs if r.get("source") == "archive"),
        "runs": runs,
    }


@app.get("/api/library/{run_id}")
def library_get(run_id: str):
    """Full record for one run — metrics, repair report and per-iteration
    history — in the same shape the live pipeline's ``done`` event carries, so
    the UI can render a reopened run with the identical components."""
    run = mesh_library.get_run(run_id)
    if run is None:
        raise HTTPException(404, "run not found")
    return {
        **run,
        "original_url": f"/api/library/{run_id}/mesh/generated",
        "corrected_url": f"/api/library/{run_id}/mesh/corrected",
        "image_url": f"/api/library/{run_id}/image",
    }


@app.get("/api/library/{run_id}/mesh/{which}")
def library_mesh(run_id: str, which: str):
    path = mesh_library.resolve_file(run_id, which)
    if path is None:
        raise HTTPException(404, f"no '{which}' mesh saved for this run")
    return FileResponse(path, media_type="model/obj",
                        filename=mesh_library.download_name(run_id, which))


@app.get("/api/library/{run_id}/image")
def library_image(run_id: str):
    """The photo the run started from — the thumbnail in the UI's run list."""
    path = mesh_library.resolve_file(run_id, "image")
    if path is None:
        raise HTTPException(404, "no input image saved for this run")
    media = {".png": "image/png", ".webp": "image/webp", ".bmp": "image/bmp"}.get(
        path.suffix.lower(), "image/jpeg")
    return FileResponse(path, media_type=media)


@app.delete("/api/library/{run_id}")
def library_delete(run_id: str):
    """Delete a saved run and its meshes. Irreversible, and deliberately not
    offered for archive entries, whose files are shared with the batch
    pipeline's own output folder."""
    ok, message = mesh_library.delete_run(run_id)
    if not ok:
        raise HTTPException(404 if message == "run not found" else 400, message)
    return {"ok": True, "id": run_id}


@app.post("/api/jobs/{job_id}/save")
def library_save_job(job_id: str):
    """Archive a finished job into the library by hand.

    Jobs are saved automatically when they finish; this is the retry path for
    when that write failed (full disk, permissions) and the escape hatch for a
    job that finished before the auto-save existed.
    """
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    if job.status != "done" or not job.record:
        raise HTTPException(400, f"job is '{job.status}' — only finished jobs can be saved")
    if job.library_id and mesh_library.get_run(job.library_id):
        return {"ok": True, "run_id": job.library_id, "already_saved": True}
    try:
        entry = _save_to_library(job)
    except Exception as exc:
        raise HTTPException(500, f"could not save run: {type(exc).__name__}: {exc}")
    return {"ok": True, "run_id": entry["id"], "run": entry}


@app.post("/api/jobs")
async def create_job(
    image: UploadFile = File(...),
    generator: str = Form("shape-e"),
    num_views: int = Form(8),
    outer_iters: int = Form(5),
    render: bool = Form(True),
    vlm: str = Form("off"),
):
    if generator not in GEN_SCRIPTS:
        raise HTTPException(400, f"Unknown generator '{generator}'. Options: {sorted(GEN_SCRIPTS)}")
    if vlm not in VLM_CHOICES:
        raise HTTPException(400, f"Unknown vlm '{vlm}'. Options: {list(VLM_CHOICES)}")
    if vlm == "local" and not LLAVA_GGUF.exists():
        raise HTTPException(400, f"Local VLM checkpoint not found: {LLAVA_GGUF}")
    if vlm.startswith("claude") and not _anthropic_key_present():
        raise HTTPException(
            400,
            "ANTHROPIC_API_KEY not set in .env — cannot use the API VLM backend. "
            "Note that a Claude Pro subscription does not include API access; "
            "credits are purchased separately at console.anthropic.com.",
        )
    ext = Path(image.filename or "").suffix.lower()
    if ext not in ALLOWED_IMG:
        raise HTTPException(400, f"Unsupported image type '{ext}'. Allowed: {sorted(ALLOWED_IMG)}")

    job_id = uuid.uuid4().hex[:12]
    name = Path(image.filename).stem or "model"
    jdir = JOBS_DIR / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    img_path = jdir / f"input{ext}"
    img_path.write_bytes(await image.read())

    opts = {
        "image": img_path,
        "generator": generator,
        "num_views": int(num_views),
        "outer_iters": int(outer_iters),
        "render": bool(render),
        "vlm": vlm,
    }
    job = Job(id=job_id, name=name, dir=jdir, opts=opts)
    JOBS[job_id] = job

    threading.Thread(target=_run_job, args=(job, opts), daemon=True).start()
    return {"job_id": job_id, "name": name}


@app.get("/api/jobs/{job_id}/events")
def stream_events(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")

    def gen():
        idx = 0
        yield ": connected\n\n"
        while True:
            with job._lock:
                pending = job.events[idx:]
                idx = len(job.events)
            for ev in pending:
                yield f"data: {json.dumps(ev)}\n\n"
                if ev["type"] in ("done", "error"):
                    return
            if job.status in ("done", "error"):
                # flush any final events then stop
                with job._lock:
                    pending = job.events[idx:]
                    idx = len(job.events)
                for ev in pending:
                    yield f"data: {json.dumps(ev)}\n\n"
                return
            time.sleep(0.25)
            yield ": ping\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return {"id": job.id, "name": job.name, "status": job.status, "record": job.record}


@app.get("/api/jobs/{job_id}/mesh/{which}")
def get_mesh(job_id: str, which: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    path = job.original_mesh if which == "original" else job.corrected_mesh
    if not path or not Path(path).exists():
        raise HTTPException(404, f"{which} mesh not ready")
    return FileResponse(path, media_type="model/obj", filename=Path(path).name)


# ── Worker ──────────────────────────────────────────────────────────────────
def _run_job(job: Job, opts: dict) -> None:
    job.status = "running"
    started = time.time()
    job.append({"type": "status", "stage": "start", "message": f"Job {job.id} started"})
    try:
        mesh_path, mesh = _generate_gated(job, opts)
        job.original_mesh = mesh_path
        job.stats["generated"] = {
            "vertices": int(mesh.vertices.shape[0]),
            "faces": int(mesh.faces.shape[0]),
        }
        job.append({
            "type": "generated",
            **job.stats["generated"],
            "mesh_url": f"/api/jobs/{job.id}/mesh/original",
        })

        corrected, result = _correct(job, mesh, opts)
        job.corrected_mesh = corrected
        job.stats["corrected"] = {
            "vertices": int(result.mesh.vertices.shape[0]),
            "faces": int(result.mesh.faces.shape[0]),
        }
        job.seconds = round(time.time() - started, 2)

        record = _build_record(job, result)
        job.record = record

        # Archive both meshes into generated_meshes/ before announcing "done":
        # the job directory is scratch, so this is the copy that survives, and
        # the done event carries the library id so the UI can link to it.
        try:
            entry = _save_to_library(job)
            record["library_id"] = entry["id"]
            record["library_dir"] = str(LIBRARY_DIR / entry["id"])
        except Exception as exc:
            job.append({
                "type": "saved", "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "message": ("Could not archive this run to generated_meshes/ — "
                            "the meshes are still downloadable from this job."),
            })

        job.status = "done"
        job.append({
            "type": "done",
            "record": record,
            "original_url": f"/api/jobs/{job.id}/mesh/original",
            "corrected_url": f"/api/jobs/{job.id}/mesh/corrected",
        })
    except Exception as exc:  # surface failure to the UI
        job.status = "error"
        job.append({"type": "error", "message": str(exc)})


def _save_to_library(job: Job) -> dict:
    """Copy this job's generated + corrected mesh, input photo and metrics into
    the run library. Raises on failure; callers decide how loud that is."""
    entry = mesh_library.save_run(
        name=job.name,
        generator=job.opts.get("generator", "unknown"),
        job_id=job.id,
        image=job.opts.get("image"),
        generated_mesh=job.original_mesh,
        corrected_mesh=job.corrected_mesh,
        record=job.record or {},
        options={k: job.opts.get(k) for k in ("num_views", "outer_iters", "render", "vlm")},
        seconds=job.seconds,
        stats=job.stats,
    )
    job.library_id = entry["id"]
    job.append({
        "type": "saved",
        "ok": True,
        "run_id": entry["id"],
        "dir": str(LIBRARY_DIR / entry["id"]),
        "files": entry.get("files", {}),
        "message": f"Run archived to generated_meshes/{entry['id']}",
    })
    return entry


def _gate_score(mesh: trimesh.Trimesh, critic) -> tuple:
    """Mesh-level badness in [0, 1] (higher = worse) plus its breakdown.

    Combines the two signals that are already trusted elsewhere in the
    pipeline, so the gate agrees with what the loop will later report rather
    than introducing a third opinion:

    * ``loop_score`` — topology/quality penalties (components, genus, face
      quality) from :func:`compute_loop_metrics`, and
    * the critic's mean per-vertex anomaly.

    Weighted toward ``loop_score``, which is the opposite of what it looks like
    it should be, so: the critic is validated at Pearson r=0.94 but that is a
    *within-mesh* correlation — it ranks vertices against each other, and its
    features are z-scores and neighbourhood deviations, which are relative by
    construction. Measured across meshes of deliberately increasing brokenness
    (clean box → 25% of faces removed plus floaters) the critic's MEAN score
    moves the wrong way, 0.19 → 0.26 → 0.21, because when every vertex is bad
    none of them is anomalous relative to the rest. ``loop_score`` over the
    same series is monotone, 0.01 → 0.39 → 0.58. So the critic stays in as a
    minority term for surface-level noise it does catch, and the absolute
    judgement rests on the metric that actually tracks absolute quality.

    The threshold this feeds is calibrated on synthetic damage, not on a
    labelled set of real Shap-E failures; treat ``AGD_GEN_GATE_SCORE`` as a
    knob to tune once real pass/fail examples are collected, not a constant.
    """
    from refinement.loop import compute_loop_metrics

    metrics = compute_loop_metrics(mesh)
    try:
        critic_mean = float(np.mean(critic.score(mesh))) if mesh.vertices.shape[0] else 1.0
    except Exception:
        critic_mean = 0.0
    score = float(np.clip(0.75 * metrics.loop_score + 0.25 * critic_mean, 0.0, 1.0))
    return score, metrics, critic_mean


def _generate_gated(job: Job, opts: dict) -> tuple:
    """Generate, score, and re-roll the seed until the mesh clears the gate.

    Returns ``(mesh_path, mesh)`` for the best attempt — "best", not "last", so
    a run that never clears the threshold still hands the loop the least-bad
    sample rather than whatever came out of the final try.
    """
    generator = opts["generator"]
    gate_on = (
        GATE_ENABLED
        and generator not in ONLINE_GENERATORS   # no seed / costs credits
        and GATE_MAX_ATTEMPTS > 1
    )
    if not gate_on:
        path = _generate(job, opts)
        mesh = _load_mesh(path)
        if mesh is None:
            raise RuntimeError(f"{generator} produced no usable geometry")
        return path, mesh

    critic = build_critic(CriticConfig(
        use_gnn=USE_GNN_CRITIC,
        gnn_checkpoint=str(GNN_CHECKPOINT) if USE_GNN_CRITIC else None,
    ))

    best = None            # (score, path, mesh)
    for attempt in range(GATE_MAX_ATTEMPTS):
        seed = 42 + attempt * 1000
        path = _generate(job, opts, seed=seed, attempt=attempt)
        mesh = _load_mesh(path)
        if mesh is None:
            job.append({"type": "gen_gate", "attempt": attempt, "seed": seed,
                        "status": "no_geometry"})
            continue

        score, metrics, critic_mean = _gate_score(mesh, critic)
        passed = score <= GATE_MAX_SCORE
        job.append({
            "type": "gen_gate",
            "attempt": attempt,
            "attempts_allowed": GATE_MAX_ATTEMPTS,
            "seed": seed,
            "score": score,
            "threshold": GATE_MAX_SCORE,
            "critic_mean": critic_mean,
            "loop_score": metrics.loop_score,
            "components": metrics.components,
            "genus": metrics.genus,
            "status": "passed" if passed else "rerolling",
        })
        if best is None or score < best[0]:
            best = (score, path, mesh)
        if passed:
            break

    if best is None:
        raise RuntimeError(f"{generator} produced no usable geometry in "
                           f"{GATE_MAX_ATTEMPTS} attempts")
    if best[0] > GATE_MAX_SCORE:
        job.append({
            "type": "gen_gate", "status": "exhausted",
            "score": best[0], "threshold": GATE_MAX_SCORE,
            "message": ("No sample cleared the quality gate — refining the "
                        "best of them. Expect limited improvement: refinement "
                        "cannot reconstruct shape the generator never produced."),
        })
    return best[1], best[2]


def _generate(job: Job, opts: dict, seed: Optional[int] = None,
              attempt: int = 0) -> Path:
    """Generate a mesh from the uploaded image using the chosen generator.

    Local generators share the CUDA venv (it has torch); they write an
    ``.obj`` into the job dir, which we then locate generically.
    """
    generator = opts["generator"]
    script = GEN_SCRIPTS[generator]
    is_online = generator in ONLINE_GENERATORS
    if not script.exists():
        raise RuntimeError(f"Generator script missing: {script}")

    # Online generators (Tripo3D) run in this server's own venv — no torch/GPU,
    # just HTTP. Local generators need the shared CUDA venv.
    if is_online:
        interpreter = sys.executable
        if not _tripo_key_present():
            raise RuntimeError("Tripo3D_API_KEY not set in .env — cannot use the online generator.")
    else:
        interpreter = str(GEN_PY)
        if not GEN_PY.exists():
            raise RuntimeError(f"Generation venv not found at {GEN_PY}")

    label = {"shape-e": "Shap-E", "tripo3d": "Tripo3D"}.get(generator, generator)

    # Each gate attempt writes into its own directory: the mesh is located by
    # picking the newest .obj below, so sharing one directory across retries
    # would let an earlier attempt's file be picked up (or be silently
    # overwritten, losing the best-of-N candidate we may need to fall back to).
    out_dir = job.dir if attempt == 0 else job.dir / f"attempt_{attempt:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [interpreter, str(script),
           "--images", str(opts["image"]),
           "--output", str(out_dir)]
    if seed is not None and not is_online:
        cmd += ["--seed", str(seed)]
    # Shap-E / Tripo3D use their own defaults — no other CLI args needed.

    # One *local* generation on the GPU at a time (see GEN_LOCK). Online jobs do
    # not touch the GPU, so they skip the lock and don't block queued GPU jobs.
    use_lock = not is_online
    if use_lock:
        if not GEN_LOCK.acquire(blocking=False):
            job.append({"type": "stage", "stage": "triposr",
                        "message": "Waiting for the GPU (another generation is running)…"})
            GEN_LOCK.acquire()
    try:
        suffix = f" — attempt {attempt + 1}" if attempt else ""
        job.append({"type": "stage", "stage": "triposr",
                    "message": f"Generating 3D mesh from the image ({label}){suffix}…"})
        # PYTHONIOENCODING pins the child's stdout to UTF-8, and encoding/errors
        # pin our side of the pipe to match. Without both, text=True decodes with
        # the system codepage (cp1252 here) and any non-ASCII glyph a generator
        # prints raises UnicodeEncodeError in the child or UnicodeDecodeError in
        # the reader -- either way the run dies on a *log line*, not on real work.
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            bufsize=1, env=env, cwd=str(_ROOT),
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                job.append({"type": "triposr", "line": line})
        proc.wait()
    finally:
        if use_lock:
            GEN_LOCK.release()
    if proc.returncode != 0:
        raise RuntimeError(f"{label} generation failed (exit {proc.returncode})")

    # Locate the produced mesh (newest .obj in the job dir).
    objs = sorted(out_dir.glob("*.obj"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not objs:
        raise RuntimeError(f"{label} did not write an .obj mesh")
    return objs[0]


def _correct(job: Job, mesh: trimesh.Trimesh, opts: dict):
    # The uploaded photo, still sitting in the job dir — this is what makes
    # detection and repair image-grounded instead of self-consistency-only.
    reference_image = opts.get("image")

    cfg = RefinementLoopConfig(
        outer_iters=opts["outer_iters"],
        render_views=opts["render"],
        num_views=opts["num_views"],
        repair_topology=True,
        repair_every=0,            # repair once (iter 0), not repeatedly
        min_face_fraction=0.002,   # remove only genuine micro-floaters — keep real parts (petals)
        fill_holes=False,          # don't close legitimate openings on already-clean meshes
        # Volumetric re-extraction: rebuild the mesh as one watertight shell so
        # refinement starts from clean topology. This is the stage that fixes
        # the through-holes and interpenetrating blobs the optimizer provably
        # cannot (vertex movement cannot change genus or component count), and
        # the guard is re-baselined after it so the area it legitimately
        # removes is not charged against refinement. Off for Tripo3D, whose
        # meshes are already clean and would only lose detail to voxelisation.
        voxel_repair=(opts["generator"] not in ONLINE_GENERATORS),
        voxel_resolution=160,
        # Image-guided carve: restore photo-correct holes/outline (e.g. the two
        # holes of an "8") the generator dropped — the topological fix the
        # silhouette optimiser cannot make. Only when a reference photo exists.
        visual_hull=(reference_image is not None
                     and opts["generator"] not in ONLINE_GENERATORS),
        keep_best=True,
        save_history=True,
        reference_image=reference_image,   # ← CLIP-vs-photo detection (ImageReferenceDetector)
        # Geometry-preservation guard (defaults fidelity_weight=2.0,
        # max_geometry_loss=0.12): the loop can never return a mesh that lost real
        # surface area; if no non-destructive edit improves it, the original is kept.
    )
    laplacian = AnchoredLaplacianOptimizer(
        inner_steps=4, lr=0.10, lr_decay=0.9,
        lambda_geo=0.5, lambda_distill=0.5,
        use_cotangent=True, clamp_fraction=0.006,
        adaptive_schedule=True, lambda_geo_end=0.3, lambda_distill_end=0.7,
    )
    if reference_image is not None:
        # SDS (general "looks like a real object" prior, if a GPU/VRAM is
        # actually available — no-ops otherwise) -> CLIP-guided correction
        # (pulls toward matching *this* photo specifically) -> anchored
        # Laplacian smooths/stabilises every iteration.
        # silhouette_weight > 0 turns on the differentiable silhouette loss:
        # the geometric half of image-grounding, which pushes the mesh's actual
        # outline toward the photo's foreground mask. CLIP alone only nudges
        # appearance and barely moves shape (see ClipGuidedOptimizer docstring).
        clip_optimizer = ClipGuidedOptimizer(
            reference_image=reference_image,
            clip_weight=1.0,
            silhouette_weight=1.0,
        )
        sds_optimizer = SDSOptimizer()
        optimizer = CompositeOptimizer(optimizers=[sds_optimizer, clip_optimizer, laplacian])

        # One-time status so the live UI knows photo-grounded detection/
        # correction is active for this job. Always on when a reference photo
        # is available — above max_faces, the differentiable renderer (no
        # back-face culling; cost scales with full face count) cluster-
        # decimates the mesh (merges nearby vertices) instead of skipping it
        # outright, so this no longer depends on mesh size. "decimated" just
        # tells the UI whether that reduction is in effect, for information.
        n_faces = int(mesh.faces.shape[0])
        try:
            from sds_guidance import get_sds_teacher
            sds_available = get_sds_teacher() is not None
        except Exception:
            sds_available = False
        job.append({
            "type": "image_guidance",
            "faces": n_faces,
            "correction_max_faces": clip_optimizer.max_faces,
            "detection_max_faces": 40_000,  # ImageReferenceDetector's default cap
            "will_correct": True,
            "will_detect": True,
            "correction_decimated": n_faces > clip_optimizer.max_faces,
            "detection_decimated": n_faces > 40_000,
            "sds_available": sds_available,
        })
    else:
        optimizer = laplacian
        job.append({"type": "image_guidance", "faces": None, "will_correct": False, "will_detect": False})
    critic = build_critic(CriticConfig(
        use_gnn=USE_GNN_CRITIC,
        gnn_checkpoint=str(GNN_CHECKPOINT) if USE_GNN_CRITIC else None,
    ))
    # Tell the live UI which critic is scoring this job. build_critic() falls
    # back to the heuristic if torch-geometric can't load, so report what we
    # actually got, not just what we asked for.
    from critic import GnnCritic
    job.append({
        "type": "critic",
        "kind": "gnn" if isinstance(critic, GnnCritic) else "heuristic",
        "checkpoint": GNN_CHECKPOINT.name if isinstance(critic, GnnCritic) else None,
    })

    # Optional VLM detector. Off by default: the local GGUF path costs ~1-2 min
    # per view on CPU and has been measured returning a constant severity, and
    # the API path bills per call. A construction failure degrades the job to
    # geometry-only detection rather than failing it — the VLM is one of several
    # max-fused detectors, never the correction signal.
    vlm_detector = None
    vlm_choice = opts.get("vlm", "off")
    if vlm_choice != "off" and not opts["render"]:
        # No renders means no views to inspect — don't pay to load a model that
        # would never be called.
        vlm_choice = "off"
    if vlm_choice != "off":
        try:
            from lmm_detector import create_detector
            vlm_detector = create_detector(
                model_path=str(LLAVA_GGUF) if vlm_choice == "local" else vlm_choice,
                max_api_calls=VLM_MAX_API_CALLS,
            )
            # Uniform grey renders: a per-face hash palette reads as confetti to
            # an image model, which judges appearance rather than shape.
            cfg.view_color_mode = "uniform"
            job.append({
                "type": "vlm",
                "backend": "local" if vlm_choice == "local" else "api",
                "model": vlm_choice if vlm_choice != "local" else LLAVA_GGUF.name,
                "max_api_calls": VLM_MAX_API_CALLS if vlm_choice != "local" else None,
                "ok": True,
            })
        except Exception as exc:
            vlm_detector = None
            job.append({
                "type": "vlm", "backend": vlm_choice, "model": vlm_choice,
                "ok": False, "error": f"{type(exc).__name__}: {exc}",
            })
    else:
        job.append({"type": "vlm", "backend": "off", "ok": True})

    result = run_refinement_loop(
        mesh.copy(), job.dir / "loop", config=cfg,
        optimizer=optimizer, critic=critic,
        detector=vlm_detector,          # ← optional; None keeps geometry-only detection
                                        #   (wrapped into a VLMDetector by the loop)
        on_event=job.append,            # ← live stream of detect/correct events
    )

    # Report what the API backend actually spent, so cost is visible per job
    # rather than discovered on a billing page.
    usage = getattr(vlm_detector, "usage", None)
    if usage is not None:
        job.append({"type": "vlm_usage", **usage.to_dict()})

    corrected = job.dir / f"{job.name}_hallucination_free.obj"
    result.mesh.export(corrected)
    # Archiving happens in _save_to_library once the record exists, which keeps
    # both meshes together under generated_meshes/. The old flat export into
    # "Hallucination free output/meshes" is gone: it saved the corrected mesh
    # only, overwrote itself whenever two runs shared an input name, and each
    # copy would now also surface as a duplicate archive entry in the UI.
    return corrected, result


def _build_record(job: Job, result) -> dict:
    from dataclasses import asdict
    mb, ma = result.metrics_before, result.metrics_after
    rr = result.repair_report
    return {
        "name": job.name,
        "generator": job.opts.get("generator"),
        "seconds": job.seconds,
        "score_before": result.score_before,
        "score_after": result.score_after,
        "best_iteration": result.best_iteration,
        "iterations": len(result.history),
        "metrics_before": asdict(mb) if mb else None,
        "metrics_after": asdict(ma) if ma else None,
        "repair": rr.to_dict() if rr else None,
        "history": [asdict(r) for r in result.history],
        "original_url": f"/api/jobs/{job.id}/mesh/original",
        "corrected_url": f"/api/jobs/{job.id}/mesh/corrected",
    }


def _load_mesh(path: Path) -> Optional[trimesh.Trimesh]:
    mesh = trimesh.load(path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        geoms = list(mesh.geometry.values())
        if not geoms:
            return None
        mesh = trimesh.util.concatenate(geoms)
    return mesh


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
