import React from 'react'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ResponsiveContainer, LabelList,
} from 'recharts'

// The loop score is a weighted blend of four defect penalties (see
// refinement/loop.py::compute_loop_metrics). Each series below is the *weighted*
// contribution, so the stacked height equals the loop score and every segment
// shows how much that defect added. Declaration order = stack order (bottom→top)
// and is the CVD-validated adjacency teal→blue→amber→pink.
const SERIES = [
  { key: 'genus', name: 'Genus', color: '#0d9488', weight: 0.2, src: 'genus_penalty' },
  { key: 'components', name: 'Components', color: '#2563eb', weight: 0.3, src: 'comp_penalty' },
  { key: 'spectral', name: 'Spectral irregularity', color: '#d97706', weight: 0.2, src: 'spec_penalty' },
  { key: 'quality', name: 'Face quality', color: '#db2777', weight: 0.3, src: 'quality_penalty' },
]

function row(label, m) {
  const out = { label }
  for (const s of SERIES) out[s.key] = Number((s.weight * (m[s.src] ?? 0)).toFixed(4))
  out.total = Number(SERIES.reduce((a, s) => a + out[s.key], 0).toFixed(3))
  return out
}

export default function ScoreBreakdownChart({ before, after }) {
  if (!before || !after) return null
  const data = [row('Before', before), row('After', after)]

  return (
    <div className="chart">
      <div className="chart-title">Hallucination score</div>
      <p className="chart-desc">
        The loop score (0–1, lower is better) is a weighted blend of four
        defect signals. Each stacked segment is that defect&rsquo;s contribution, so
        the total bar height <i>is</i> the score. A shorter bar after correction means
        hallucinations were removed and the segment that shrank tells you
         which defect was fixed.
      </p>
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={data} margin={{ top: 16, right: 16, bottom: 4, left: -8 }} barCategoryGap="28%">
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
          <XAxis dataKey="label" stroke="#94a3b8" tick={{ fontSize: 13, fill: '#334155' }} />
          <YAxis stroke="#94a3b8" tick={{ fontSize: 12, fill: '#64748b' }} domain={[0, 'auto']} />
          <Tooltip
            contentStyle={{ background: '#fff', border: '1px solid #e2e8f0', borderRadius: 8, boxShadow: '0 2px 8px rgba(15,23,42,0.08)' }}
            formatter={(v, n) => [Number(v).toFixed(3), n]}
          />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          {SERIES.map((s, i) => (
            <Bar
              key={s.key}
              dataKey={s.key}
              name={s.name}
              stackId="score"
              fill={s.color}
              stroke="#ffffff"
              strokeWidth={1.5}
            >
              {i === SERIES.length - 1 && (
                <LabelList
                  dataKey="total"
                  position="top"
                  formatter={(v) => Number(v).toFixed(2)}
                  style={{ fontSize: 12, fontWeight: 700, fill: '#0f172a' }}
                />
              )}
            </Bar>
          ))}
        </BarChart>
      </ResponsiveContainer>
      <div className="chart-foot">
        Weights: components &amp; face-quality 0.30 each · genus &amp; spectral 0.20 each.
      </div>
    </div>
  )
}
