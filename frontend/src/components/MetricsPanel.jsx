import React from 'react'

function pct(before, after) {
  if (!before || Math.abs(before) < 1e-9) return 0
  return (100 * (before - after)) / before
}

function StatCard({ label, before, after, lowerBetter = true, fmt = (v) => v }) {
  const improved = lowerBetter ? after < before - 1e-6 : after > before + 1e-6
  const same = Math.abs(after - before) < 1e-6
  const cls = same ? 'flat' : improved ? 'good' : 'bad'
  return (
    <div className={`stat ${cls}`}>
      <div className="stat-label">{label}</div>
      <div className="stat-row">
        <span className="stat-before">{fmt(before)}</span>
        <span className="stat-arrow">→</span>
        <span className="stat-after">{fmt(after)}</span>
      </div>
      <div className={`stat-delta ${cls}`}>
        {same ? 'unchanged' : `${improved ? '▼' : '▲'} ${Math.abs(pct(before, after)).toFixed(1)}%`}
      </div>
    </div>
  )
}

export default function MetricsPanel({ model }) {
  if (!model) return null
  const mb = model.metrics_before || {}
  const ma = model.metrics_after || {}
  const repair = model.repair || {}

  const f1 = (v) => (v ?? 0).toFixed(3)
  const i0 = (v) => `${v ?? 0}`

  return (
    <div className="metrics">
      <div className="verdict">
        <span className={`badge ${model.score_after < model.score_before - 1e-3 ? 'badge-good' : 'badge-flat'}`}>
          {model.score_after < model.score_before - 1e-3 ? 'Hallucination reduced' : 'Already clean'}
        </span>
        <span className="verdict-sub">
          {model.best_iteration >= 0 ? `best iter ${model.best_iteration}` : 'input kept (no edit beat it)'} · {model.iterations} rounds · {model.seconds}s
        </span>
      </div>

      <div className="stat-grid">
        <StatCard label="Loop score" before={model.score_before} after={model.score_after} fmt={f1} />
        <StatCard label="Components" before={mb.components} after={ma.components} fmt={i0} />
        <StatCard label="Genus" before={mb.genus} after={ma.genus} fmt={(v) => (v ?? 0).toFixed(1)} />
        <StatCard label="Spectral irregularity" before={mb.spectral_irregularity} after={ma.spectral_irregularity} fmt={f1} />
        <StatCard label="Face quality penalty" before={mb.quality_penalty} after={ma.quality_penalty} fmt={f1} />
      </div>

      {repair.actions && (
        <div className="repair">
          <div className="repair-title">Structural repair</div>
          <div className="repair-actions">
            {(repair.actions.length ? repair.actions : ['none']).map((a) => (
              <span key={a} className="tag">{a.replace(/_/g, ' ')}</span>
            ))}
          </div>
          <div className="repair-grid">
            <span>components {repair.components_before} → {repair.components_after}</span>
            <span>genus {(repair.genus_before ?? 0).toFixed(1)} → {(repair.genus_after ?? 0).toFixed(1)}</span>
            <span>faces {repair.faces_before} → {repair.faces_after}</span>
            <span>verts {repair.vertices_before} → {repair.vertices_after}</span>
            <span>watertight: {String(repair.watertight_after)}</span>
          </div>
        </div>
      )}
    </div>
  )
}
