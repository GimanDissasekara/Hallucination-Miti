"""Lightweight `.env` loader for AGD pipeline I/O paths (no external dependency).

Both the TripoSR generation script (`scripts/triposr_generate.py`, runs in the
TripoSR venv) and the AGD pipeline (`src/agd_pipeline.py`, runs in the EXP_06 root
`.venv`) import this so every input/output location lives in a single `.env` at the
repo root. Only the standard library is used, so it works in any environment.

Precedence: built-in DEFAULTS  <  .env file  <  real environment variables.
"""

from __future__ import annotations

import os
from pathlib import Path

# src/config_env.py  ->  repo root is two levels up.
REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = REPO_ROOT / ".env"

DEFAULTS = {
    "IMAGE_INPUT_DIR": "triposr_inputs",
    "MESH_DIR": "generated_meshes",
    "AGD_OUTPUT_DIR": "agd_outputs/triposr",
}


def load_env(env_file: Path | None = None) -> dict:
    """Return merged settings: DEFAULTS < .env file < process environment."""
    values = dict(DEFAULTS)
    path = env_file or ENV_FILE
    if path.exists():
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            values[key.strip()] = val.strip().strip('"').strip("'")
    for key in values:
        if os.environ.get(key):
            values[key] = os.environ[key]
    return values


def get_path(key: str, env: dict | None = None) -> Path:
    """Resolve a path setting to an absolute Path.

    Relative values are anchored to the repo root; absolute values are used
    as-is. `~` is expanded.
    """
    env = env or load_env()
    raw = env.get(key, DEFAULTS.get(key, ""))
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p)
