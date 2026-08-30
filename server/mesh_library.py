"""On-disk library of pipeline runs, kept under ``generated_meshes/``.

Every finished job stores *both* halves of the experiment side by side — the
generated (hallucinated) mesh exactly as the generator produced it, and the
corrected (hallucination-free) mesh the loop returned — together with the input
photo and the full metric record. Before this existed, only the corrected mesh
was archived (into "Hallucination free output/meshes"), so the before/after pair
that the whole thesis argument rests on could not be reconstructed after the
server restarted: job dirs live under ``server/_jobs`` which is git-ignored and
routinely wiped.

Layout — one directory per run::

    generated_meshes/
        20260803-142530_sofa_a1b2c3d4/
            generated.obj             <- hallucinated, straight from the generator
            hallucination_free.obj    <- corrected
            input.jpg                 <- the photo the run started from
            run.json                  <- metrics, history, options, provenance
        CAr_triposr.obj               <- pre-existing loose meshes, left untouched

Directories, not loose files: ``scripts/hallucination_free.py`` treats
``generated_meshes/`` as its *input* folder and globs it non-recursively
(``in_dir.iterdir()`` filtered by suffix), so anything saved in a subdirectory is
invisible to it. Writing ``*_hallucination_free.obj`` files flat into the same
folder would instead feed every corrected mesh back in as a fresh input on the
next batch run.

Older results are surfaced read-only rather than migrated (see
:func:`_archive_runs`), so nothing on disk is moved, rewritten, or deleted to
make the new layout work.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[1]

LIBRARY_DIR = Path(os.environ.get("AGD_LIBRARY_DIR", str(_ROOT / "generated_meshes")))
# Where the batch CLI (scripts/hallucination_free.py) has historically written.
# Read-only here: it is the source for the "archive" entries.
LEGACY_DIR = _ROOT / "Hallucination free output"
LEGACY_MESHES = LEGACY_DIR / "meshes"
LEGACY_MANIFEST = LEGACY_DIR / "manifest.json"

MESH_EXTS = {".obj", ".ply", ".stl"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

GENERATED_NAME = "generated.obj"
CORRECTED_NAME = "hallucination_free.obj"
RECORD_NAME = "run.json"

ARCHIVE_PREFIX = "archive-"
# Run ids end up in URLs and are joined onto LIBRARY_DIR; keep them boring.
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")

# Accepted aliases for the two meshes, so callers can say either "original" (the
# vocabulary the live UI uses) or "generated" (what the file is called on disk).
_WHICH = {
    "generated": "generated", "original": "generated", "hallucinated": "generated",
    "corrected": "corrected", "hallucination_free": "corrected", "fixed": "corrected",
    "image": "image", "input": "image", "photo": "image",
}


# ── helpers ─────────────────────────────────────────────────────────────────
def _slug(text: str, limit: int = 48) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "")).strip("._-")
    return s[:limit] or "model"


def _now() -> float:
    return time.time()


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts))


def _write_json(path: Path, payload: dict) -> None:
    """Write via a temp file + replace so a crash mid-write cannot leave a
    half-written run.json that would make the run unreadable afterwards."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _size(path: Optional[Path]) -> Optional[int]:
    try:
        return path.stat().st_size if path and path.exists() else None
    except OSError:
        return None


def _copy(src: Optional[Path], dest: Path) -> Optional[str]:
    if not src:
        return None
    src = Path(src)
    if not src.exists():
        return None
    shutil.copy2(src, dest)
    return dest.name


def _improvement(before: Optional[float], after: Optional[float]) -> Optional[float]:
    """Fractional drop in loop score, positive = better. ``None`` when either
    end is missing or the run started from a perfect 0."""
    if before in (None, 0) or after is None:
        return None
    try:
        return (float(before) - float(after)) / float(before)
    except (TypeError, ZeroDivisionError):
        return None


def _run_dir(run_id: str) -> Optional[Path]:
    """Resolve a run id to its directory, or ``None`` if it is not a real run.

    Both checks matter: the regex rejects separators and ``..`` outright, and
    the containment check catches anything that still resolves outside the
    library (symlinks, 8.3 short names, drive-relative paths on Windows).
    """
    if not run_id or not _RUN_ID_RE.match(run_id):
        return None
    base = LIBRARY_DIR.resolve()
    try:
        d = (LIBRARY_DIR / run_id).resolve()
    except OSError:
        return None
    if d != base and base not in d.parents:
        return None
    return d if d.is_dir() else None


# ── saving ──────────────────────────────────────────────────────────────────
def save_run(
    *,
    name: str,
    generator: str = "unknown",
    job_id: Optional[str] = None,
    image: Optional[Path] = None,
    generated_mesh: Optional[Path] = None,
    corrected_mesh: Optional[Path] = None,
    record: Optional[dict] = None,
    options: Optional[dict] = None,
    seconds: Optional[float] = None,
    stats: Optional[dict] = None,
) -> dict:
    """Persist one run into the library and return its summary.

    Copies (never moves) the files it is given, so the job directory stays
    intact for the live UI to keep serving from while the job is still open.
    """
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    created = _now()

    stem = f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(created))}_{_slug(name)}"
    if job_id:
        stem = f"{stem}_{_slug(job_id, 12)}"
    run_dir = LIBRARY_DIR / stem
    n = 1
    while run_dir.exists():          # same name inside the same second
        n += 1
        run_dir = LIBRARY_DIR / f"{stem}-{n}"
    run_dir.mkdir(parents=True)
    run_id = run_dir.name

    files: Dict[str, Optional[str]] = {
        "generated": _copy(generated_mesh, run_dir / GENERATED_NAME),
        "corrected": _copy(corrected_mesh, run_dir / CORRECTED_NAME),
        "image": None,
    }
    if image and Path(image).exists():
        files["image"] = _copy(Path(image), run_dir / f"input{Path(image).suffix.lower()}")

    record = record or {}
    entry = {
        "id": run_id,
        "name": name,
        "source": "run",
        "deletable": True,
        "job_id": job_id,
        "generator": generator,
        "created_at": created,
        "created_iso": _iso(created),
        "seconds": seconds,
        "options": options or {},
        "score_before": record.get("score_before"),
        "score_after": record.get("score_after"),
        "improvement": _improvement(record.get("score_before"), record.get("score_after")),
        "best_iteration": record.get("best_iteration"),
        "iterations": record.get("iterations"),
        "stats": stats or {},
        "files": files,
        "bytes": {
            "generated": _size(run_dir / files["generated"]) if files["generated"] else None,
            "corrected": _size(run_dir / files["corrected"]) if files["corrected"] else None,
        },
        "metrics_before": record.get("metrics_before"),
        "metrics_after": record.get("metrics_after"),
        "repair": record.get("repair"),
        "history": record.get("history") or [],
    }
    _write_json(run_dir / RECORD_NAME, entry)
    return summarize(entry)


def summarize(entry: dict) -> dict:
    """Listing-sized view of a run: everything except the per-iteration history,
    which is the bulk of the payload and is only needed once a run is opened."""
    out = {k: v for k, v in entry.items() if k != "history"}
    out["has_history"] = bool(entry.get("history"))
    out["has_generated"] = bool((entry.get("files") or {}).get("generated"))
    out["has_corrected"] = bool((entry.get("files") or {}).get("corrected"))
    out["has_image"] = bool((entry.get("files") or {}).get("image"))
    return out


# ── reading: saved runs ─────────────────────────────────────────────────────
def _load_saved(run_dir: Path) -> Optional[dict]:
    """Read one run directory. Falls back to whatever files are actually there
    when run.json is missing or corrupt, so a bad write loses the metrics but
    never the meshes."""
    entry = _read_json(run_dir / RECORD_NAME)
    if not isinstance(entry, dict):
        entry = None

    present = {
        "generated": GENERATED_NAME if (run_dir / GENERATED_NAME).exists() else None,
        "corrected": CORRECTED_NAME if (run_dir / CORRECTED_NAME).exists() else None,
        "image": next((p.name for p in sorted(run_dir.glob("input.*"))
                       if p.suffix.lower() in IMAGE_EXTS), None),
    }
    if entry is None:
        # Recover only if a mesh is actually there. A folder holding just an
        # image (a half-written run, or someone's scratch directory) is not a
        # run and must not appear in the library.
        if not (present["generated"] or present["corrected"]):
            return None                      # not one of ours — leave it alone
        stat = run_dir.stat()
        return {
            "id": run_dir.name,
            "name": run_dir.name,
            "source": "run",
            "deletable": True,
            "generator": "unknown",
            "created_at": stat.st_mtime,
            "created_iso": _iso(stat.st_mtime),
            "incomplete": True,              # record lost; files recovered
            "files": present,
            "bytes": {k: _size(run_dir / v) for k, v in present.items() if v and k != "image"},
            "history": [],
        }

    entry["id"] = run_dir.name               # the directory is the identity
    entry.setdefault("source", "run")
    entry.setdefault("deletable", True)
    # Trust the filesystem over the record: a file deleted by hand should not
    # leave the UI offering a download that 404s, and a file present under the
    # canonical name should still be served if the record lost track of it.
    stored = entry.get("files") or {}
    entry["files"] = {
        key: (stored.get(key) if stored.get(key) and (run_dir / stored[key]).exists()
              else present[key])
        for key in ("generated", "corrected", "image")
    }
    return entry


def _saved_runs() -> List[dict]:
    if not LIBRARY_DIR.exists():
        return []
    out = []
    for d in sorted(LIBRARY_DIR.iterdir()):
        if d.is_dir() and not d.name.startswith("."):
            entry = _load_saved(d)
            if entry:
                out.append(entry)
    return out


# ── reading: archive (pre-library results, read-only) ───────────────────────
def _archive_runs() -> List[dict]:
    """Everything produced before the library existed, exposed read-only.

    Three sources, in precedence order, so nothing is listed twice:

    1. ``Hallucination free output/manifest.json`` — complete batch-CLI runs
       that already carry metrics and history.
    2. Remaining ``*_hallucination_free.obj`` in that folder — corrected meshes
       from earlier live jobs whose metrics were never persisted anywhere.
    3. Loose meshes at the top of ``generated_meshes/`` — generator output with
       no correction attached.
    """
    entries: List[dict] = []
    seen_names: set = set()
    seen_files: set = set()

    manifest = _read_json(LEGACY_MANIFEST) if LEGACY_MANIFEST.exists() else None
    default_ts = LEGACY_MANIFEST.stat().st_mtime if LEGACY_MANIFEST.exists() else _now()
    for model in (manifest or {}).get("models", []) or []:
        name = model.get("name")
        if not name:
            continue
        orig = model.get("original_mesh")
        corr = model.get("corrected_mesh")
        paths = {
            "generated": LEGACY_MESHES / orig if orig else None,
            "corrected": LEGACY_MESHES / corr if corr else None,
            "image": None,
        }
        paths = {k: (p if p and p.exists() else None) for k, p in paths.items()}
        if not any(paths.values()):
            continue
        newest = max((p.stat().st_mtime for p in paths.values() if p), default=default_ts)
        entries.append({
            "id": f"{ARCHIVE_PREFIX}{_slug(name)}",
            "name": name,
            "source": "archive",
            "deletable": False,
            "generator": "batch",
            "created_at": newest,
            "created_iso": _iso(newest),
            "seconds": model.get("seconds"),
            "score_before": model.get("score_before"),
            "score_after": model.get("score_after"),
            "improvement": _improvement(model.get("score_before"), model.get("score_after")),
            "best_iteration": model.get("best_iteration"),
            "iterations": model.get("iterations"),
            "metrics_before": model.get("metrics_before"),
            "metrics_after": model.get("metrics_after"),
            "repair": model.get("repair"),
            "history": model.get("history") or [],
            "files": {k: (p.name if p else None) for k, p in paths.items()},
            "bytes": {k: _size(p) for k, p in paths.items() if k != "image"},
            "_paths": paths,
        })
        seen_names.add(name)
        seen_files.update(p.name for p in paths.values() if p)

    if LEGACY_MESHES.exists():
        for p in sorted(LEGACY_MESHES.glob("*_hallucination_free.obj")):
            if p.name in seen_files:
                continue
            name = p.name[: -len("_hallucination_free.obj")]
            if name in seen_names:
                continue
            orig = next((q for q in LEGACY_MESHES.glob(f"{name}_original.*")
                         if q.suffix.lower() in MESH_EXTS), None)
            paths = {"generated": orig, "corrected": p, "image": None}
            entries.append({
                "id": f"{ARCHIVE_PREFIX}{_slug(name)}",
                "name": name,
                "source": "archive",
                "deletable": False,
                "generator": "unknown",
                "created_at": p.stat().st_mtime,
                "created_iso": _iso(p.stat().st_mtime),
                "history": [],
                "files": {k: (q.name if q else None) for k, q in paths.items()},
                "bytes": {k: _size(q) for k, q in paths.items() if k != "image"},
                "_paths": paths,
            })
            seen_names.add(name)

    if LIBRARY_DIR.exists():
        for p in sorted(LIBRARY_DIR.iterdir()):
            if not p.is_file() or p.suffix.lower() not in MESH_EXTS:
                continue
            if p.stem in seen_names:
                continue
            paths = {"generated": p, "corrected": None, "image": None}
            entries.append({
                "id": f"{ARCHIVE_PREFIX}{_slug(p.stem)}",
                "name": p.stem,
                "source": "archive",
                "deletable": False,
                "generator": "unknown",
                "created_at": p.stat().st_mtime,
                "created_iso": _iso(p.stat().st_mtime),
                "history": [],
                "files": {"generated": p.name, "corrected": None, "image": None},
                "bytes": {"generated": _size(p), "corrected": None},
                "_paths": paths,
            })
            seen_names.add(p.stem)

    # Ids are derived from names, so two differently-named files can still
    # collide after slugging ("sofa 02" and "sofa_02"). Disambiguate rather
    # than let one entry shadow the other's files.
    used: Dict[str, int] = {}
    for e in entries:
        base = e["id"]
        if base in used:
            used[base] += 1
            e["id"] = f"{base}-{used[base]}"
        else:
            used[base] = 1
    return entries


def _archive_index() -> Dict[str, dict]:
    return {e["id"]: e for e in _archive_runs()}


# ── public read API ─────────────────────────────────────────────────────────
def list_runs(include_archive: bool = True) -> List[dict]:
    """All runs, newest first: saved runs plus (optionally) the read-only
    archive of results produced before the library existed."""
    entries = [summarize(e) for e in _saved_runs()]
    if include_archive:
        entries += [summarize({k: v for k, v in e.items() if k != "_paths"})
                    for e in _archive_runs()]
    entries.sort(key=lambda e: e.get("created_at") or 0, reverse=True)
    return entries


def get_run(run_id: str) -> Optional[dict]:
    """Full record for one run, history included."""
    if run_id.startswith(ARCHIVE_PREFIX):
        entry = _archive_index().get(run_id)
        return {k: v for k, v in entry.items() if k != "_paths"} if entry else None
    d = _run_dir(run_id)
    return _load_saved(d) if d else None


def resolve_file(run_id: str, which: str) -> Optional[Path]:
    """Absolute path to one of a run's files, or ``None``.

    ``which`` is one of generated/original, corrected, or image (aliases in
    :data:`_WHICH`).
    """
    key = _WHICH.get((which or "").lower())
    if key is None:
        return None
    if run_id.startswith(ARCHIVE_PREFIX):
        entry = _archive_index().get(run_id)
        p = (entry or {}).get("_paths", {}).get(key)
        return p if p and Path(p).exists() else None
    d = _run_dir(run_id)
    if not d:
        return None
    entry = _load_saved(d) or {}
    fname = (entry.get("files") or {}).get(key)
    if not fname:
        return None
    p = d / fname
    return p if p.exists() else None


def download_name(run_id: str, which: str, run: Optional[dict] = None) -> str:
    """Human-meaningful filename for a download — ``sofa_generated.obj`` rather
    than the on-disk ``generated.obj``, which is identical for every run."""
    run = run or get_run(run_id) or {}
    key = _WHICH.get((which or "").lower(), "generated")
    base = _slug(run.get("name") or run_id)
    src = (run.get("files") or {}).get(key) or ""
    ext = Path(src).suffix or (".png" if key == "image" else ".obj")
    suffix = {"generated": "_generated", "corrected": "_hallucination_free", "image": "_input"}[key]
    return f"{base}{suffix}{ext}"


def delete_run(run_id: str) -> Tuple[bool, str]:
    """Delete a saved run. Archive entries are refused: those files predate the
    library and are shared with the batch pipeline's own output folder."""
    if run_id.startswith(ARCHIVE_PREFIX):
        return False, "Archive entries are read-only — delete those files by hand if you mean to."
    d = _run_dir(run_id)
    if not d:
        return False, "run not found"
    # Only remove directories that look like ours, never an arbitrary folder
    # that happens to sit in generated_meshes/.
    if not ((d / RECORD_NAME).exists() or (d / GENERATED_NAME).exists()
            or (d / CORRECTED_NAME).exists()):
        return False, "not a library run directory — refusing to delete"
    shutil.rmtree(d)
    return True, "deleted"


def stats() -> dict:
    used = 0
    if LIBRARY_DIR.exists():
        used = sum((_size(p) or 0) for p in LIBRARY_DIR.rglob("*") if p.is_file())
    return {
        "dir": str(LIBRARY_DIR),
        "runs": len(_saved_runs()),
        "archive": len(_archive_runs()),
        "bytes": used,
    }


if __name__ == "__main__":       # quick inspection: python server/mesh_library.py
    for r in list_runs():
        print(f"{r['created_iso']}  {r['source']:<8} {r['id']:<44} {r['name']}")
    print(json.dumps(stats(), indent=2))
