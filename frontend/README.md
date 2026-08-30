# Hallucination-Free 3D — live React app

Upload a photo in the browser and watch the whole AGD pipeline run **live**:

```
image → TripoSR (photo→mesh) → render → detect hallucinations → correct loop → save
```

TripoSR generation and each correction iteration (topology repair, detector
severities, score drop) stream into the UI over Server-Sent Events. When the
loop finishes you get an interactive **original vs corrected** 3D comparison
plus the before/after metrics and the convergence chart.

## Run (two processes)

**1. Backend** (FastAPI, EXP_06 root `.venv`) — from the repo root:

```powershell
.venv\Scripts\python.exe server\app.py     # http://localhost:8000
```

**2. Frontend** (Vite dev server) — proxies `/api` to the backend:

```powershell
cd frontend
npm install        # first time only
npm run dev        # http://localhost:5173
```

Open http://localhost:5173, drop an image, and click
**“Generate & correct hallucinations.”**

## Options in the UI

| Option | Effect |
|---|---|
| Generator | **Shap-E** (MIT, light, ~4 GB) or **TripoSR** (MIT) for image→mesh |
| Remove background | TripoSR only; better for real photos (first run downloads the rembg model) |
| Multi-view detection | render + detector severities each iteration (off = faster, critic-only) |
| Views / Loop iters / Resolution | quality vs speed knobs (Resolution is TripoSR only) |

> CPU TripoSR is ~40–60 s per image; enable the GPU (see the main README) for
> faster generation. Use **0 views + detection off + 3 iters** for the snappiest demo.

## Architecture

- **Backend** [`server/app.py`](../server/app.py): `POST /api/jobs` (multipart
  image) starts a worker thread that shells out to the TripoSR venv, then runs
  the correction loop in-process with an `on_event` callback; `GET
  /api/jobs/{id}/events` is the SSE stream; `GET /api/jobs/{id}/mesh/{original|corrected}`
  serves the `.obj`.
- **Frontend** reads the SSE stream, drives the pipeline strip + live log +
  severity gauge, and loads the served meshes into the three.js viewers.

## Offline / batch mode (no backend)

You can also feed the app from the batch orchestrator instead of the live
backend:

```powershell
.venv\Scripts\python.exe scripts\hallucination_free.py `
    --num-views 12 --outer-iters 6 --frontend-public frontend\public
```

This writes `frontend/public/outputs/manifest.json` + meshes; the app lists them
under “open a previous run.”

## Tech

React 18 · Vite (with `/api` SSE proxy) · three.js via `@react-three/fiber` +
`@react-three/drei` · `recharts`. Backend: FastAPI + uvicorn (in the EXP_06 root
`.venv`; see `requirements.txt`).
