// Client for the thesis-figure capture endpoints (server/app.py). Lets any
// view in the app save a screenshot straight into thesis/latex/figures/<slug>.png
// under its correct name, instead of a manual screenshot -> rename -> move.

export async function listThesisFigures() {
  const res = await fetch('/api/thesis-figures')
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  return res.json()
}

export async function saveThesisFigure(slug, dataUrl) {
  const res = await fetch(`/api/thesis-figures/${encodeURIComponent(slug)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image: dataUrl }),
  })
  if (!res.ok) {
    const detail = await res.json().catch(() => null)
    throw new Error(detail?.detail || `HTTP ${res.status}`)
  }
  return res.json()
}
