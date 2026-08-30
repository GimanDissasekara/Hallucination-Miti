import React, { useEffect, useMemo, useState } from 'react'
import { downloadFile } from '../lib/download.js'
import {
  formatBytes, formatWhen, generatorLabel, imageUrl, meshUrl, runFileName,
} from '../lib/library.js'

// The saved-run browser. Replaces the old flat row of name buttons, which came
// from a static manifest and could only ever show the two meshes the batch CLI
// had copied into the Vite public folder.
//
// Two kinds of entry appear here, and the difference is worth showing rather
// than hiding: "run" entries were saved by this app and own their folder under
// generated_meshes/ (both meshes, the input photo, the metrics); "archive"
// entries are earlier results discovered on disk, kept read-only because their
// files are shared with the batch pipeline's output folder.

const FILTERS = [
  { id: 'all', label: 'All' },
  { id: 'run', label: 'From this app' },
  { id: 'archive', label: 'Archive' },
]

function ScoreLine({ run }) {
  const { score_before: before, score_after: after, improvement } = run
  if (before == null || after == null) {
    return <div className="run-score run-score-none">no saved metrics</div>
  }
  const pct = improvement == null ? null : improvement * 100
  const cls = pct == null ? 'flat' : pct > 0.5 ? 'good' : pct < -0.5 ? 'bad' : 'flat'
  return (
    <div className="run-score">
      <span className="run-score-nums">{before.toFixed(3)} → {after.toFixed(3)}</span>
      {pct != null && (
        <span className={`run-delta ${cls}`}>
          {pct > 0.5 ? `−${pct.toFixed(0)}%` : pct < -0.5 ? `+${Math.abs(pct).toFixed(0)}%` : 'no change'}
        </span>
      )}
    </div>
  )
}

function RunCard({ run, active, onOpen, onDelete, busy }) {
  const [confirm, setConfirm] = useState(false)

  // Drop the confirm prompt if the user walks away from it.
  useEffect(() => {
    if (!confirm) return undefined
    const t = setTimeout(() => setConfirm(false), 5000)
    return () => clearTimeout(t)
  }, [confirm])

  const bytes = (run.bytes?.generated || 0) + (run.bytes?.corrected || 0)
  const pieces = [
    run.has_generated ? 'generated' : null,
    run.has_corrected ? 'corrected' : null,
  ].filter(Boolean)

  return (
    <article className={`run-card ${active ? 'run-card-on' : ''}`}>
      <button
        className="run-thumb"
        onClick={() => onOpen(run)}
        disabled={busy}
        title={busy ? 'A run is in progress' : `Open ${run.name}`}
      >
        {run.has_image ? (
          <img src={imageUrl(run.id)} alt="" loading="lazy" />
        ) : (
          <span className="run-thumb-fallback" aria-hidden="true">
            {(run.name || '?').trim().charAt(0).toUpperCase()}
          </span>
        )}
        {run.source === 'archive' && <span className="run-badge">Archive</span>}
      </button>

      <div className="run-body">
        <div className="run-name" title={run.name}>{run.name}</div>
        <div className="run-meta">
          {generatorLabel(run.generator)} · {formatWhen(run.created_at)}
        </div>
        <ScoreLine run={run} />
        <div className="run-files">
          {pieces.length === 2 ? 'both meshes' : pieces.length ? `${pieces[0]} only` : 'no mesh'}
          {bytes ? ` · ${formatBytes(bytes)}` : ''}
          {run.incomplete ? ' · record lost' : ''}
        </div>

        <div className="run-actions">
          <button className="chip" onClick={() => onOpen(run)} disabled={busy}>Open</button>
          <button
            className="chip"
            disabled={!run.has_generated}
            title="Download the mesh as the generator produced it"
            onClick={() => downloadFile(meshUrl(run.id, 'generated'), runFileName(run, 'generated'))}
          >
            Generated
          </button>
          <button
            className="chip"
            disabled={!run.has_corrected}
            title="Download the corrected, hallucination-free mesh"
            onClick={() => downloadFile(meshUrl(run.id, 'corrected'), runFileName(run, 'corrected'))}
          >
            Corrected
          </button>
          {run.deletable && (
            confirm ? (
              <>
                <button
                  className="chip chip-danger"
                  onClick={() => { setConfirm(false); onDelete(run) }}
                  title={`Permanently delete generated_meshes/${run.id}`}
                >
                  Delete for good
                </button>
                <button className="chip" onClick={() => setConfirm(false)}>Cancel</button>
              </>
            ) : (
              <button
                className="chip chip-quiet"
                onClick={() => setConfirm(true)}
                title="Delete this run and its meshes from disk"
              >
                Delete
              </button>
            )
          )}
        </div>
      </div>
    </article>
  )
}

export default function RunLibrary({
  library, loading, error, stale, activeId, onOpen, onDelete, onRefresh, busy,
}) {
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState('all')

  const runs = library?.runs || []
  const shown = useMemo(() => {
    const q = query.trim().toLowerCase()
    return runs.filter((r) => {
      if (filter !== 'all' && r.source !== filter) return false
      if (!q) return true
      return `${r.name} ${r.generator}`.toLowerCase().includes(q)
    })
  }, [runs, query, filter])

  return (
    <section className="library">
      <div className="library-head">
        <div>
          <h2 className="library-title">
            Saved runs{runs.length ? <span className="library-count">{runs.length}</span> : null}
          </h2>
          <p className="library-sub">
            Every finished run is written to <code>generated_meshes/</code> — the generated
            (hallucinated) mesh and the corrected one, side by side, with the input photo and
            metrics. Open one to load it back into the viewers.
          </p>
        </div>
        <div className="library-tools">
          <input
            className="library-search"
            type="search"
            placeholder="Search by name…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            disabled={!runs.length}
          />
          <div className="library-filters">
            {FILTERS.map((f) => {
              const n = f.id === 'all' ? runs.length : runs.filter((r) => r.source === f.id).length
              return (
                <button
                  key={f.id}
                  className={`chip ${filter === f.id ? 'chip-on' : ''}`}
                  onClick={() => setFilter(f.id)}
                  disabled={!n && f.id !== 'all'}
                >
                  {f.label}{n ? ` (${n})` : ''}
                </button>
              )
            })}
          </div>
          <button className="chip" onClick={onRefresh} disabled={loading}>
            {loading ? 'Refreshing…' : 'Refresh'}
          </button>
        </div>
      </div>

      {error && (
        <div className="library-empty err">
          Cannot load saved runs: {error}
          <div className="library-empty-sub">
            {stale ? (
              <>
                Stop it in its terminal and start it again —{' '}
                <code>{'.venv\\Scripts\\python.exe server\\app.py'}</code> — then hit Refresh.
              </>
            ) : (
              <>Is <code>server/app.py</code> running on port 8000?</>
            )}
          </div>
        </div>
      )}

      {!error && !runs.length && (
        <div className="library-empty">
          {loading ? 'Loading saved runs…' : 'No saved runs yet.'}
          <div className="library-empty-sub">
            Finished runs are archived automatically to <code>{library?.dir || 'generated_meshes/'}</code>.
          </div>
        </div>
      )}

      {!error && runs.length > 0 && !shown.length && (
        <div className="library-empty">
          No runs match this filter.
          <div className="library-empty-sub">Clear the search box or pick a different tab.</div>
        </div>
      )}

      {shown.length > 0 && (
        <div className="library-grid">
          {shown.map((r) => (
            <RunCard
              key={r.id}
              run={r}
              active={r.id === activeId}
              onOpen={onOpen}
              onDelete={onDelete}
              busy={busy}
            />
          ))}
        </div>
      )}
    </section>
  )
}
