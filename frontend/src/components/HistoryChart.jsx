import React from 'react'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
} from 'recharts'

export default function HistoryChart({ history }) {
  if (!history || !history.length) return null
  const data = history.map((h) => ({
    iter: h.iteration,
    combined: Number(h.combined_score?.toFixed(4)),
    loop: Number(h.loop_score?.toFixed(4)),
    severity: Number(h.mean_view_severity?.toFixed(4)),
  }))

  return (
    <div className="chart">
      <div className="chart-title">Convergence</div>
      <p className="chart-desc">
        How the correction loop drives the mesh down over iterations. Loop
        score is the geometric hallucination measure; view severity is
        the per render detector signal; combined is what the loop actually
        minimises. A falling curve that flattens shows the loop converged rather than overshooting.
      </p>
      <ResponsiveContainer width="100%" height={240}>
        <LineChart data={data} margin={{ top: 8, right: 16, bottom: 4, left: -12 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis dataKey="iter" stroke="#94a3b8" tick={{ fontSize: 12, fill: '#64748b' }} />
          <YAxis stroke="#94a3b8" tick={{ fontSize: 12, fill: '#64748b' }} domain={[0, 'auto']} />
          <Tooltip contentStyle={{ background: '#ffffff', border: '1px solid #e2e8f0', borderRadius: 8, boxShadow: '0 2px 8px rgba(15,23,42,0.08)' }} />
          <Legend />
          <Line type="monotone" dataKey="combined" stroke="#2563eb" strokeWidth={2} dot={{ r: 3 }} name="combined" />
          <Line type="monotone" dataKey="loop" stroke="#7c3aed" strokeWidth={2} dot={{ r: 3 }} name="loop score" />
          <Line type="monotone" dataKey="severity" stroke="#db2777" strokeWidth={2} dot={{ r: 3 }} name="view severity" />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
