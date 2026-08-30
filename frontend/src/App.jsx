import React, { useCallback, useEffect, useRef, useState } from 'react'
import html2canvas from 'html2canvas'
import PipelineFlow from './components/PipelineFlow.jsx'
import UploadPanel from './components/UploadPanel.jsx'
import LiveProgress from './components/LiveProgress.jsx'
import MeshViewer from './components/MeshViewer.jsx'
import MetricsPanel from './components/MetricsPanel.jsx'
import HistoryChart from './components/HistoryChart.jsx'
import ScoreBreakdownChart from './components/ScoreBreakdownChart.jsx'
import TopologyChart from './components/TopologyChart.jsx'
import FigureCapture from './components/FigureCapture.jsx'
import RunLibrary from './components/RunLibrary.jsx'
import { downloadFile } from './lib/download.js'
import * as library from './lib/library.js'

const IDLE = {
  status: 'idle',
  statusText: 'Upload an image to begin',
  stageStatus: {},
  log: [],
  latest: { iteration: 0, outer_iters: 0, top_views: [] },
  imageGuidance: null,
  critic: null,
  vlm: null,
  vlmUsage: null,
  history: [],
  originalUrl: null,
  correctedUrl: null,
  record: null,
  jobId: null,
  name: null,
  libraryId: null,   // set once the run is archived under generated_meshes/
  saveError: null,   // auto-archive failed — offer a retry instead of silence
}

function startRunning(name) {
  return {
    ...IDLE,
    status: 'running',
    statusText: `Generating from “${name}”…`,
    stageStatus: { generate: 'active' },
    log: [{ kind: 'info', text: `Job started for “${name}”` }],
    name,
  }
}

// Filesystem-safe base name for the downloaded meshes.
function meshBaseName(live) {
  const raw = live.record?.name || live.name || 'model'
  return String(raw).replace(/[^\w.-]+/g, '_').replace(/^_+|_+$/g, '') || 'model'
}

function pushLog(log, kind, text) {
  return [...log, { kind, text }].slice(-60)
}

function reduceEvent(prev, ev) {
  const next = { ...prev, latest: { ...prev.latest }, stageStatus: { ...prev.stageStatus } }
  switch (ev.type) {
    case 'status':
      next.statusText = ev.message || prev.statusText
      break
    case 'stage':
      // Backend still uses the channel name "triposr" for the generation stage
      // regardless of generator; the message itself names the actual one (Shap-E/TripoSR).
      if (ev.stage === 'triposr') {
        next.stageStatus.generate = 'active'
        next.statusText = ev.message
        next.log = pushLog(prev.log, 'stage', ev.message)
      }
      break
    case 'triposr':
      next.stageStatus.generate = 'active'
      next.log = pushLog(prev.log, 'gen', ev.line)
      break
    case 'generated':
      next.stageStatus.generate = 'done'
      next.stageStatus['correct-loop'] = 'active'
      next.originalUrl = ev.mesh_url
      next.statusText = 'Mesh generated — starting correction loop'
      next.log = pushLog(prev.log, 'good', `Mesh generated: ${ev.vertices.toLocaleString()} verts · ${ev.faces.toLocaleString()} faces`)
      break
    case 'loop_start':
      next.stageStatus['correct-loop'] = 'active'
      next.latest.outer_iters = ev.outer_iters
      next.latest.loop_score = ev.loop_score
      next.latest.components = ev.components
      next.latest.genus = ev.genus
      next.log = pushLog(prev.log, 'info', `Correction loop: score ${ev.loop_score.toFixed(3)} · ${ev.components} components · genus ${ev.genus.toFixed(1)}`)
      break
    case 'repair':
      next.stageStatus['correct-loop'] = 'active'
      next.log = pushLog(prev.log, 'repair', `Repair @it${ev.iteration}: ${ev.actions.join(', ')} · components ${ev.components_before}→${ev.components_after} · genus ${ev.genus_before.toFixed(1)}→${ev.genus_after.toFixed(1)}`)
      break
    case 'render':
      next.stageStatus.render = 'active'
      next.log = pushLog(prev.log, 'info', `Rendering ${ev.num_views} views @it${ev.iteration}…`)
      break
    case 'image_guidance':
      next.imageGuidance = ev
      if (ev.faces == null) {
        next.log = pushLog(prev.log, 'info', 'Photo-grounded correction unavailable (no reference image)')
      } else if (ev.correction_decimated) {
        next.log = pushLog(prev.log, 'good', `Photo-grounded correction enabled — mesh has ${ev.faces.toLocaleString()} faces, rendering a simplified proxy (up to ${ev.correction_max_faces.toLocaleString()} faces) each step`)
      } else {
        next.log = pushLog(prev.log, 'good', `Photo-grounded correction enabled — comparing against the input photo (${ev.faces.toLocaleString()} faces)`)
      }
      if (ev.faces != null) {
        next.log = pushLog(prev.log, ev.sds_available ? 'good' : 'info',
          ev.sds_available
            ? 'Diffusion-model (SDS) correction also active this run'
            : 'Diffusion-model (SDS) correction unavailable this run (needs a free GPU) — using CLIP-only correction')
      }
      break
    case 'critic':
      next.critic = ev
      next.log = pushLog(prev.log, ev.kind === 'gnn' ? 'good' : 'info',
        ev.kind === 'gnn'
          ? `Learned GNN critic active (${ev.checkpoint}) — graph-aware per-vertex scoring`
          : 'Heuristic critic active — fixed per-vertex feature blend')
      break
    case 'vlm':
      next.vlm = ev
      if (ev.backend === 'off') {
        next.log = pushLog(prev.log, 'info', 'VLM detection off — geometric detectors only')
      } else if (!ev.ok) {
        next.log = pushLog(prev.log, 'warn',
          `VLM unavailable (${ev.error}) — continuing with geometric detectors only`)
      } else if (ev.backend === 'api') {
        next.log = pushLog(prev.log, 'good',
          `Frontier VLM detection active (${ev.model}) — capped at ${ev.max_api_calls} billed calls this job`)
      } else {
        next.log = pushLog(prev.log, 'info',
          `Local VLM detection active (${ev.model}) — CPU, roughly 1–2 min per view`)
      }
      break
    case 'vlm_usage':
      next.vlmUsage = ev
      if (ev.calls > 0) {
        next.log = pushLog(prev.log, 'info',
          `VLM API usage: ${ev.calls} calls · ${(ev.input_tokens + ev.output_tokens).toLocaleString()} tokens · ≈$${ev.est_cost_usd.toFixed(3)}`)
      }
      break
    case 'detect':
      next.stageStatus.render = 'done'
      next.stageStatus.detect = 'active'
      next.latest.mean_severity = ev.mean_severity
      next.latest.top_views = ev.top_views || []
      next.latest.imageReference = ev.image_reference || null
      next.log = pushLog(prev.log, 'detect', `Detected hallucination severity ${(ev.mean_severity * 100).toFixed(0)}% (max ${(ev.max_severity * 100).toFixed(0)}%) across ${ev.n_views} views`)
      break
    case 'iteration':
      next.stageStatus.detect = 'done'
      next.latest.iteration = ev.iteration
      next.latest.loop_score = ev.loop_score
      next.latest.components = ev.components
      next.latest.genus = ev.genus
      if (ev.mean_severity != null) next.latest.mean_severity = ev.mean_severity
      next.history = [...prev.history, {
        iteration: ev.iteration,
        combined_score: ev.combined,
        loop_score: ev.loop_score,
        mean_view_severity: ev.mean_severity,
      }]
      next.log = pushLog(prev.log, 'iter', `Iter ${ev.iteration}: loop ${ev.loop_score.toFixed(3)} · components ${ev.components} · severity ${((ev.mean_severity || 0) * 100).toFixed(0)}%`)
      break
    case 'loop_done':
      next.stageStatus.render = 'done'
      next.stageStatus.detect = 'done'
      next.log = pushLog(prev.log, 'good', `Loop done: ${ev.score_before.toFixed(3)} → ${ev.score_after.toFixed(3)}`)
      break
    case 'saved':
      // The backend archives both meshes into generated_meshes/ before it
      // announces "done". A failure here is not fatal — the job's own copies
      // are still downloadable — but it must be visible, or the run is silently
      // lost when the job dir is cleaned up.
      if (ev.ok) {
        next.libraryId = ev.run_id
        next.saveError = null
        next.log = pushLog(prev.log, 'good', ev.message || `Run saved to generated_meshes/${ev.run_id}`)
      } else {
        next.saveError = ev.error || 'unknown error'
        next.log = pushLog(prev.log, 'warn', `${ev.message || 'Could not save run'} (${ev.error})`)
      }
      break
    case 'done':
      next.status = 'done'
      next.statusText = 'Hallucination-free mesh ready'
      next.stageStatus = { generate: 'done', render: 'done', detect: 'done', 'correct-loop': 'done', save: 'done' }
      next.record = ev.record
      next.correctedUrl = ev.corrected_url
      next.originalUrl = prev.originalUrl || ev.original_url
      next.libraryId = ev.record?.library_id || prev.libraryId
      next.log = pushLog(prev.log, 'good', 'Corrected mesh ready')
      break
    case 'error':
      next.status = 'error'
      next.statusText = 'Pipeline error'
      next.stageStatus = markError(prev.stageStatus)
      next.log = pushLog(prev.log, 'err', ev.message)
      break
    default:
      break
  }
  return next
}

function markError(stageStatus) {
  const s = { ...stageStatus }
  for (const k of Object.keys(s)) if (s[k] === 'active') s[k] = 'error'
  return s
}

// Screenshots the whole app viewport (sidebar + both mesh viewers + metrics),
// for thesis figures that are a picture of the running application rather
// than of one mesh (e.g. fig_6_1_application). Renders WebGL <canvas>
// elements as their current bitmap, which is why MeshViewer's canvases are
// created with preserveDrawingBuffer: true.
async function captureFullPage(rootEl) {
  if (!rootEl) return null
  const canvas = await html2canvas(rootEl, {
    backgroundColor: '#ffffff',
    scale: Math.min(2, window.devicePixelRatio || 1),
    useCORS: true,
    logging: false,
  })
  return canvas.toDataURL('image/png')
}

export default function App() {
  const [live, setLive] = useState(IDLE)
  // Saved runs, live from the backend's generated_meshes/ library. Previously
  // this was a fetch of the static /outputs/manifest.json, which only the batch
  // CLI ever wrote — runs made in this app never showed up in it.
  const [lib, setLib] = useState(null)
  const [libLoading, setLibLoading] = useState(true)
  const [libError, setLibError] = useState(null)
  const [libStale, setLibStale] = useState(false)   // backend up, but pre-library build
  const [health, setHealth] = useState(null)   // which optional backends are usable
  const esRef = useRef(null)
  const appRef = useRef(null)

  const refreshLibrary = useCallback(async () => {
    setLibLoading(true)
    try {
      setLib(await library.fetchLibrary())
      setLibError(null)
      setLibStale(false)
    } catch (err) {
      // A 404 means the backend answered but has no /api/library route — it is
      // running a build from before the run library existed. Python does not
      // hot-reload, so the fix is restarting the server, not retrying.
      const stale = err.status === 404
      setLibStale(stale)
      setLibError(stale
        ? 'the backend on :8000 is running an older build, with no /api/library route'
        : String(err.message || err))
    } finally {
      setLibLoading(false)
    }
  }, [])

  useEffect(() => {
    refreshLibrary()
    // Drives which VLM options the upload panel offers: the local checkpoint
    // may be absent and the API key may be unset, and picking either then
    // would only earn a 400 from the server.
    fetch('/api/health')
      .then((r) => (r.ok ? r.json() : null))
      .then(setHealth)
      .catch(() => setHealth(null))
    return () => esRef.current?.close()
  }, [refreshLibrary])

  async function handleSubmit(file, opts) {
    esRef.current?.close()
    setLive(startRunning(file.name))

    const fd = new FormData()
    fd.append('image', file)
    fd.append('generator', String(opts.generator))
    fd.append('render', String(opts.render))
    fd.append('num_views', String(opts.num_views))
    fd.append('outer_iters', String(opts.outer_iters))
    fd.append('vlm', String(opts.vlm ?? 'off'))

    let res
    try {
      res = await fetch('/api/jobs', { method: 'POST', body: fd })
    } catch {
      setLive((l) => reduceEvent(l, { type: 'error', message: 'Cannot reach backend /api — is server/app.py running on :8000?' }))
      return
    }
    if (!res.ok) {
      const t = await res.text().catch(() => res.statusText)
      setLive((l) => reduceEvent(l, { type: 'error', message: `Upload rejected: ${t}` }))
      return
    }
    const { job_id } = await res.json()
    setLive((l) => ({ ...l, jobId: job_id }))

    const es = new EventSource(`/api/jobs/${job_id}/events`)
    esRef.current = es
    es.onmessage = (e) => {
      const ev = JSON.parse(e.data)
      setLive((prev) => reduceEvent(prev, ev))
      // The run lands in generated_meshes/ just before "done" — pull the list
      // again so it appears without a page reload.
      if (ev.type === 'saved' && ev.ok) refreshLibrary()
      if (ev.type === 'done' || ev.type === 'error') es.close()
    }
    es.onerror = () => {
      setLive((prev) => (prev.status === 'running'
        ? reduceEvent(prev, { type: 'error', message: 'Live connection lost' })
        : prev))
      es.close()
    }
  }

  // Open a saved run: fetch the full record (the listing omits the
  // per-iteration history) and point the viewers at the library's copies, so a
  // reopened run renders through exactly the same components as a live one.
  async function openRun(run) {
    if (!run) return
    try {
      const full = await library.fetchRun(run.id)
      esRef.current?.close()
      setLive({
        ...IDLE,
        status: 'done',
        statusText: `${full.source === 'archive' ? 'Archived result' : 'Saved run'} · ${full.name}`,
        stageStatus: { generate: 'done', render: 'done', detect: 'done', 'correct-loop': 'done', save: 'done' },
        record: full,
        originalUrl: full.files?.generated ? full.original_url : null,
        correctedUrl: full.files?.corrected ? full.corrected_url : null,
        history: full.history || [],
        name: full.name || null,
        libraryId: full.id,
        log: [{ kind: 'info', text: `Opened ${full.id}` }],
      })
    } catch (err) {
      setLibError(`Could not open ${run.name}: ${err.message || err}`)
    }
  }

  async function deleteRun(run) {
    try {
      await library.deleteRun(run.id)
      // Don't leave the viewers pointing at files that no longer exist.
      setLive((l) => (l.libraryId === run.id ? IDLE : l))
      refreshLibrary()
    } catch (err) {
      setLibError(`Could not delete ${run.name}: ${err.message || err}`)
    }
  }

  // Retry path for a job whose auto-archive failed (disk full, permissions).
  async function retrySave() {
    if (!live.jobId) return
    try {
      const res = await fetch(`/api/jobs/${live.jobId}/save`, { method: 'POST' })
      if (!res.ok) throw new Error(await res.text().catch(() => res.statusText))
      const data = await res.json()
      setLive((l) => ({ ...l, libraryId: data.run_id, saveError: null }))
      refreshLibrary()
    } catch (err) {
      setLive((l) => ({ ...l, saveError: String(err.message || err) }))
    }
  }

  async function saveMeshes() {
    const base = meshBaseName(live)
    if (live.originalUrl) await downloadFile(live.originalUrl, `${base}_generated.obj`)
    if (live.correctedUrl) await downloadFile(live.correctedUrl, `${base}_hallucination_free.obj`)
  }

  const busy = live.status === 'running'
  const started = live.status !== 'idle'
  const record = live.record
  const canSave = !!(live.originalUrl || live.correctedUrl)

  return (
    <div className="app" ref={appRef}>
      <header className="app-head">
        <div>
          <h1>Hallucination-Free 3D</h1>
          <p className="subtitle">
            Upload a photo → a 3D model is generated → hallucinations are detected &amp; corrected live
          </p>
        </div>
      </header>

      <PipelineFlow status={live.stageStatus} />

      <div className="top-grid">
        <UploadPanel onSubmit={handleSubmit} busy={busy} health={health} scanning={live.stageStatus.generate === 'active'} />
        {started ? (
          <LiveProgress live={live} />
        ) : (
          <div className="live live-idle">
            <p>Pick an image and hit Generate &amp; correct. You'll see the generator build the mesh,
              then the loop detect hallucinations and correct them iteration by iteration.</p>
            <p className="live-idle-note">
              Both meshes — the generated one and the corrected one — are saved automatically to{' '}
              <code>generated_meshes/</code> when the run finishes.
              {lib?.count ? ` ${lib.count} saved run${lib.count === 1 ? '' : 's'} are listed below.` : ''}
            </p>
          </div>
        )}
      </div>

      {started && (
        <div className="viewer-section">
          <div className="viewer-toolbar">
            <span className="viewer-toolbar-title">3D models</span>
            <div className="viewer-toolbar-actions">
              {live.saveError ? (
                <span className="save-state save-state-bad">
                  Not saved to library — {live.saveError}
                  <button className="chip" onClick={retrySave} disabled={!live.jobId}>Retry</button>
                </span>
              ) : live.libraryId ? (
                <span className="save-state" title={`generated_meshes/${live.libraryId}`}>
                  Saved in library
                </span>
              ) : null}
              <FigureCapture
                getImage={() => captureFullPage(appRef.current)}
                buttonLabel="Save full-page figure"
                defaultSlug="fig_6_1_application"
              />
              <button
                className="save-btn"
                onClick={saveMeshes}
                disabled={!canSave}
                title="Download the generated mesh and the corrected (hallucination-free) mesh as .obj files"
              >
                Save meshes
              </button>
            </div>
          </div>
          <div className="viewer-grid">
            <MeshViewer
              url={live.originalUrl}
              label="Original (hallucinated)"
              color="#ef4444"
              downloadName={`${meshBaseName(live)}_generated.obj`}
            />
            <MeshViewer
              url={live.correctedUrl}
              label="Corrected (hallucination-free)"
              color="#2563eb"
              downloadName={`${meshBaseName(live)}_hallucination_free.obj`}
            />
          </div>
        </div>
      )}

      {/* Archive entries recovered from disk may have no metrics saved with
          them — show the meshes and say so, rather than rendering panels full
          of NaNs. */}
      {record && !library.hasMetrics(record) && (
        <div className="library-empty">
          No metrics were saved with this result.
          <div className="library-empty-sub">
            It predates the run library, so only the mesh files survive. Re-run the
            image to get a full report.
          </div>
        </div>
      )}

      {record && library.hasMetrics(record) && (
        <>
          <div className="bottom-grid">
            <MetricsPanel model={record} />
            <HistoryChart history={record.history?.length ? record.history : live.history} />
          </div>

          <div className="eval-section">
            <div className="eval-head">
              <h2 className="eval-title">Evaluation</h2>
              <p className="eval-sub">
                These charts break the single verdict above into the signals it is
                built from, so you can see why the mesh is judged
                hallucinated and what the loop actually changed.
              </p>
            </div>
            <div className="eval-grid">
              <ScoreBreakdownChart
                before={record.metrics_before}
                after={record.metrics_after}
              />
              <TopologyChart
                before={record.metrics_before}
                after={record.metrics_after}
              />
            </div>
          </div>
        </>
      )}

      <RunLibrary
        library={lib}
        loading={libLoading}
        error={libError}
        stale={libStale}
        activeId={live.libraryId}
        onOpen={openRun}
        onDelete={deleteRun}
        onRefresh={refreshLibrary}
        busy={busy}
      />

      <footer className="app-foot">
        AGD live pipeline · generate → render → detect → correct-loop → save
      </footer>
    </div>
  )
}
