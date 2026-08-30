// Client for the run library (/api/library) — every finished run, with both
// meshes, served straight from generated_meshes/ by the backend.
//
// This replaces the old /outputs/manifest.json fetch, which read a static file
// that only the batch CLI ever wrote: runs made through the app never appeared
// in it, and the meshes it pointed at had to be hand-copied into the Vite
// public folder first.

const API = '/api/library'

async function json(url, init) {
  const res = await fetch(url, init)
  if (!res.ok) {
    const detail = await res.text().catch(() => res.statusText)
    const err = new Error(detail || `HTTP ${res.status}`)
    err.status = res.status   // callers distinguish "no such route" from "no such run"
    throw err
  }
  return res.json()
}

export function fetchLibrary({ archive = true } = {}) {
  return json(`${API}?archive=${archive ? 'true' : 'false'}`)
}

/** Full record for one run — adds the per-iteration history the listing omits. */
export function fetchRun(id) {
  return json(`${API}/${encodeURIComponent(id)}`)
}

export function deleteRun(id) {
  return json(`${API}/${encodeURIComponent(id)}`, { method: 'DELETE' })
}

export function meshUrl(id, which) {
  return `${API}/${encodeURIComponent(id)}/mesh/${which}`
}

export function imageUrl(id) {
  return `${API}/${encodeURIComponent(id)}/image`
}

/** Filesystem-safe download name, matching what the backend suggests. */
export function runFileName(run, which) {
  const base = String(run?.name || run?.id || 'model')
    .replace(/[^\w.-]+/g, '_')
    .replace(/^_+|_+$/g, '') || 'model'
  return `${base}${which === 'corrected' ? '_hallucination_free' : '_generated'}.obj`
}

const GENERATORS = {
  'shape-e': 'Shap-E',
  tripo3d: 'Tripo3D',
  triposr: 'TripoSR',
  batch: 'Batch run',
  unknown: 'Unknown generator',
}

export function generatorLabel(id) {
  return GENERATORS[id] || id || 'Unknown generator'
}

/** "14:25 today" / "2 Aug, 14:25" / "2 Aug 2025" — short but unambiguous. */
export function formatWhen(epochSeconds) {
  if (!epochSeconds) return ''
  const d = new Date(epochSeconds * 1000)
  if (Number.isNaN(d.getTime())) return ''
  const now = new Date()
  const sameDay = d.toDateString() === now.toDateString()
  const time = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  if (sameDay) return `${time} today`
  const opts = d.getFullYear() === now.getFullYear()
    ? { day: 'numeric', month: 'short' }
    : { day: 'numeric', month: 'short', year: 'numeric' }
  return `${d.toLocaleDateString([], opts)}, ${time}`
}

export function formatBytes(n) {
  if (!n && n !== 0) return ''
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`
  return `${(n / (1024 * 1024)).toFixed(1)} MB`
}

/** Whether a record carries enough numbers to render the metric panels. */
export function hasMetrics(run) {
  return !!(run && (run.metrics_before || run.metrics_after) && run.score_before != null)
}
