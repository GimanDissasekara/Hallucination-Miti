import React from 'react'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ResponsiveContainer, LabelList,
} from 'recharts'

// Two-series state comparison (past vs present), not a categorical identity —
// so a muted "before" vs a highlighted "after" reads correctly and needs no
// categorical palette. Values are labelled directly on each bar (secondary
// encoding), so the comparison never rests on colour alone.
const BEFORE = '#94a3b8'
const AFTER = '#2563eb'

export default function TopologyChart({ before, after }) {
  if (!before || !after) return null
  const data = [
    {
      metric: 'Disconnected components',
      before: before.components ?? 0,
      after: after.components ?? 0,
      ideal: 1,
    },
    {
      metric: '|Genus| (spurious holes)',
      before: Math.abs(before.genus ?? 0),
      after: Math.abs(after.genus ?? 0),
      ideal: 0,
    },
  ]

  return (
    <div className="chart">
      <div className="chart-title">Topology defects</div>
      <p className="chart-desc">
        These are the structural hallucinations repair targets directly.
        A clean solid object has 1 connected component and genus 0. Bars closer to those ideals after correction mean
        floating fragments were merged and spurious holes were closed the
        contribution smoothing alone cannot make.
      </p>
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={data} margin={{ top: 16, right: 16, bottom: 4, left: -8 }} barCategoryGap="30%">
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
          <XAxis dataKey="metric" stroke="#94a3b8" tick={{ fontSize: 12, fill: '#334155' }} />
          <YAxis stroke="#94a3b8" tick={{ fontSize: 12, fill: '#64748b' }} allowDecimals={false} domain={[0, 'auto']} />
          <Tooltip
            contentStyle={{ background: '#fff', border: '1px solid #e2e8f0', borderRadius: 8, boxShadow: '0 2px 8px rgba(15,23,42,0.08)' }}
            cursor={{ fill: 'rgba(148,163,184,0.12)' }}
          />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Bar dataKey="before" name="Before (generated)" fill={BEFORE} radius={[4, 4, 0, 0]}>
            <LabelList dataKey="before" position="top" style={{ fontSize: 12, fontWeight: 700, fill: '#475569' }} />
          </Bar>
          <Bar dataKey="after" name="After (corrected)" fill={AFTER} radius={[4, 4, 0, 0]}>
            <LabelList dataKey="after" position="top" style={{ fontSize: 12, fontWeight: 700, fill: '#1d4ed8' }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <div className="chart-foot">Lower is better · ideal = 1 component, genus 0.</div>
    </div>
  )
}
