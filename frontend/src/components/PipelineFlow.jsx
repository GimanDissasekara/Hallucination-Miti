import React from 'react'

const STAGES = [
  { key: 'generate', title: 'Generate', sub: 'photo → mesh' },
  { key: 'render', title: 'Render', sub: 'multi-view' },
  { key: 'detect', title: 'Detect', sub: 'hallucinations' },
  { key: 'correct-loop', title: 'Correct loop', sub: 'repair · refine' },
  { key: 'save', title: 'Save', sub: 'hallucination-free' },
]

// status: optional map { [key]: 'pending' | 'active' | 'done' | 'error' }
export default function PipelineFlow({ status }) {
  return (
    <div className="pipeline">
      {STAGES.map((s, i) => {
        const st = status?.[s.key] || 'idle'
        return (
          <React.Fragment key={s.key}>
            <div
              className={`stage stage-${st} ${s.key === 'correct-loop' ? 'stage-hero' : ''}`}
            >
              <div className="stage-icon">
                {st === 'active' ? <span className="spin" /> : i + 1}
              </div>
              <div className="stage-title">{s.title}</div>
              <div className="stage-sub">{s.sub}</div>
            </div>
            {i < STAGES.length - 1 && <div className="stage-arrow">→</div>}
          </React.Fragment>
        )
      })}
    </div>
  )
}
