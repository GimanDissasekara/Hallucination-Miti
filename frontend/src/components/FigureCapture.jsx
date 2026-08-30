import React, { useEffect, useState } from 'react'
import { listThesisFigures, saveThesisFigure } from '../lib/figures.js'

// Reusable "save what's on screen as a numbered thesis figure" control.
// `getImage` does the actual capture (per-viewport canvas, or a whole-page
// snapshot — see MeshViewer.jsx and App.jsx for the two call sites) and must
// resolve to a PNG data URL or null. This component only owns the slug picker
// and the upload round-trip to /api/thesis-figures/<slug>.
export default function FigureCapture({ getImage, buttonLabel = 'Save figure', defaultSlug = '' }) {
  const [open, setOpen] = useState(false)
  const [figures, setFigures] = useState(null)     // slug -> {label, exists, bytes}
  const [slug, setSlug] = useState(defaultSlug)
  const [status, setStatus] = useState('idle')      // idle | busy | done | error
  const [message, setMessage] = useState('')

  useEffect(() => {
    if (!open || figures) return
    listThesisFigures()
      .then((r) => {
        setFigures(r.figures)
        if (!slug) {
          const first = Object.keys(r.figures)[0]
          if (first) setSlug(first)
        }
      })
      .catch(() => setFigures({}))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])

  async function handleSave() {
    if (!slug) return
    setStatus('busy')
    setMessage('Capturing…')
    try {
      const dataUrl = await getImage()
      if (!dataUrl) throw new Error('Nothing to capture yet')
      setMessage('Uploading…')
      const r = await saveThesisFigure(slug, dataUrl)
      setStatus('done')
      setMessage(`Saved to thesis/latex/figures/${r.slug}.png${r.replaced ? ' (replaced)' : ''}`)
      setFigures((prev) => (prev ? { ...prev, [slug]: { ...prev[slug], exists: true } } : prev))
    } catch (err) {
      setStatus('error')
      setMessage(err.message || 'Capture failed')
    }
  }

  return (
    <div className="figure-capture">
      <button className="chip" onClick={() => setOpen((o) => !o)}>
        {buttonLabel}
      </button>
      {open && (
        <div className="figure-capture-panel">
          <label className="figure-capture-row">
            <span>Figure slot</span>
            <select
              value={slug}
              onChange={(e) => { setSlug(e.target.value); setStatus('idle'); setMessage('') }}
              disabled={!figures}
            >
              {!figures && <option>Loading…</option>}
              {figures && Object.entries(figures).map(([s, info]) => (
                <option key={s} value={s}>
                  {s}{info.exists ? ' · saved' : ''} — {info.label}
                </option>
              ))}
            </select>
          </label>
          <div className="figure-capture-actions">
            <button className="chip chip-on" onClick={handleSave} disabled={!slug || status === 'busy'}>
              {status === 'busy' ? 'Working…' : 'Capture & save'}
            </button>
            <button className="chip" onClick={() => setOpen(false)}>Close</button>
          </div>
          {message && (
            <div className={`figure-capture-status ${status === 'error' ? 'is-error' : ''}`}>
              {message}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
