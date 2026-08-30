import React, { useRef, useState } from 'react'

const DEFAULTS = { generator: 'shape-e', render: true, num_views: 8, outer_iters: 5, vlm: 'off' }

const GENERATORS = [
  { id: 'shape-e', label: 'Shap-E (MIT · light)' },
  { id: 'tripo3d', label: 'Tripo3D (online API · best quality)' },
]

// Optional language-model detector. Off by default and deliberately so: the
// local checkpoint is slow on CPU and has been measured returning a constant
// severity regardless of input, and the API options are billed per call.
const VLM_OPTIONS = [
  { id: 'off', label: 'Off — geometric detectors only (default)' },
  { id: 'local', label: 'Local LLaVA-7B Q4 (CPU · slow · free)', needs: 'local' },
  { id: 'claude-haiku-4-5', label: 'Claude Haiku 4.5 (API · cheapest)', needs: 'api' },
  { id: 'claude-sonnet-5', label: 'Claude Sonnet 5 (API · balanced)', needs: 'api' },
  { id: 'claude-opus-5', label: 'Claude Opus 5 (API · most capable)', needs: 'api' },
]

function vlmHint(id, health) {
  if (id === 'off') return 'Topology, spectral and curvature signals only — no image model in the loop.'
  if (id === 'local') {
    return health && health.vlm_local_available === false
      ? 'Checkpoint not found on this machine — pick another option.'
      : 'Running locally on your machine.'
  }
  if (health && health.vlm_api_configured === false) {
    return 'ANTHROPIC_API_KEY not set in .env. A Claude Pro subscription does not include API access — credits are separate.'
  }
  const cap = health?.vlm_max_api_calls
  return `Billed per call${cap ? `, capped at ${cap} calls per job` : ''}. Typically a few cents per run; cost is reported when the job finishes.`
}

export default function UploadPanel({ onSubmit, busy, scanning, health }) {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [opts, setOpts] = useState(DEFAULTS)
  const [drag, setDrag] = useState(false)
  const inputRef = useRef(null)

  function pick(f) {
    if (!f) return
    setFile(f)
    setPreview(URL.createObjectURL(f))
  }

  function set(k, v) {
    setOpts((o) => ({ ...o, [k]: v }))
  }

  return (
    <div className="upload">
      <div
        className={`dropzone ${drag ? 'drag' : ''} ${preview ? 'has-img' : ''}`}
        onClick={() => !busy && inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault(); setDrag(false)
          if (!busy) pick(e.dataTransfer.files?.[0])
        }}
      >
        {preview ? (
          <div className={`preview-wrap ${scanning ? 'scanning' : ''}`}>
            <img src={preview} alt="input" className="preview" />
            {scanning && (
              <div className="scan-fx" aria-hidden="true">
                <div className="scan-grid" />
                <div className="scan-line" />
                <span className="scan-corner tl" />
                <span className="scan-corner tr" />
                <span className="scan-corner bl" />
                <span className="scan-corner br" />
                <div className="scan-label">ANALYZING<span className="scan-dots" /></div>
              </div>
            )}
          </div>
        ) : (
          <div className="drop-hint">
            <div className="drop-icon" aria-hidden="true" />
            <div>Drop an image here, or click to choose</div>
            <div className="drop-sub">PNG · JPG · WEBP — one centered object works best</div>
          </div>
        )}
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          hidden
          onChange={(e) => pick(e.target.files?.[0])}
        />
      </div>

      <div className="opts">
        <label className="opt num">
          Generator
          <select value={opts.generator} onChange={(e) => set('generator', e.target.value)} disabled={busy}>
            {GENERATORS.map((g) => <option key={g.id} value={g.id}>{g.label}</option>)}
          </select>
          {opts.generator === 'tripo3d' && (
            <span className="opt-hint">Online — runs on Tripo3D servers, uses your API key &amp; credits. No local GPU needed.</span>
          )}
        </label>
        <label className="opt">
          <input type="checkbox" checked={opts.render}
                 onChange={(e) => set('render', e.target.checked)} disabled={busy} />
          Multi-view detection <span className="opt-hint">(off = faster, critic-only)</span>
        </label>
        <label className="opt num">
          Views
          <input type="number" min="0" max="36" value={opts.num_views}
                 onChange={(e) => set('num_views', +e.target.value)} disabled={busy || !opts.render} />
        </label>
        <label className="opt num">
          Loop iters
          <input type="number" min="1" max="12" value={opts.outer_iters}
                 onChange={(e) => set('outer_iters', +e.target.value)} disabled={busy} />
        </label>
        <label className="opt num">
          VLM detector <span className="opt-hint">  </span>
          <select value={opts.vlm} onChange={(e) => set('vlm', e.target.value)}
                  disabled={busy || !opts.render}>
            {VLM_OPTIONS.map((v) => {
              const unavailable =
                (v.needs === 'local' && health?.vlm_local_available === false) ||
                (v.needs === 'api' && health?.vlm_api_configured === false)
              return (
                <option key={v.id} value={v.id} disabled={unavailable}>
                  {v.label}{unavailable ? ' — unavailable' : ''}
                </option>
              )
            })}
          </select>
          <span className="opt-hint">{vlmHint(opts.vlm, health)}</span>
        </label>
      </div>

      <button
        className="run-btn"
        disabled={!file || busy}
        onClick={() => onSubmit(file, opts)}
      >
        {busy ? 'Running…' : 'Generate & correct hallucinations'}
      </button>
    </div>
  )
}
