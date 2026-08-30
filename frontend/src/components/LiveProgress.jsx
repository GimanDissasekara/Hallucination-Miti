import React, { useEffect, useRef } from 'react'

function SeverityBar({ value }) {
  const pct = Math.round(Math.min(1, Math.max(0, value || 0)) * 100)
  const tone = pct > 60 ? 'sev-high' : pct > 30 ? 'sev-mid' : 'sev-low'
  return (
    <div className="sev">
      <div className="sev-track">
        <div className={`sev-fill ${tone}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="sev-val">{pct}%</span>
    </div>
  )
}

function ImageGuidanceBadge({ guidance, reference }) {
  if (!guidance || guidance.faces == null) return null
  const on = guidance.will_correct || guidance.will_detect
  const decimated = guidance.correction_decimated || guidance.detection_decimated
  const title = on
    ? decimated
      ? `Comparing renders against the uploaded photo. Mesh has ${guidance.faces.toLocaleString()} faces — above the renderer's budget, so nearby vertices are merged into a simplified proxy (up to ${guidance.correction_max_faces.toLocaleString()} faces) each step instead of skipping.`
      : `Comparing renders against the uploaded photo (mesh: ${guidance.faces.toLocaleString()} faces)`
    : 'Photo-grounded correction unavailable for this job'
  const simText = reference?.similarity != null ? ` · sim ${(reference.similarity * 100).toFixed(0)}%` : ''
  return (
    <span className={`chip img-guidance ${on ? 'chip-on' : 'chip-off'}`} title={title}>
      Photo-grounded: {on ? 'On' : 'Off'}{on ? simText : ''}{on && decimated ? ' (simplified)' : ''}
    </span>
  )
}

function SdsBadge({ guidance }) {
  if (!guidance || guidance.faces == null) return null
  const on = !!guidance.sds_available
  const title = on
    ? 'A diffusion model (Stable Diffusion 1.5) is also nudging the mesh toward looking like a plausible real object, on top of the photo-specific CLIP correction.'
    : 'Diffusion-model correction needs a free GPU (CUDA + several GB of VRAM) — not available for this job, falling back to CLIP-only correction.'
  return (
    <span className={`chip img-guidance ${on ? 'chip-on' : 'chip-off'}`} title={title}>
      SDS: {on ? 'On' : 'Off'}
    </span>
  )
}

function CriticBadge({ critic }) {
  if (!critic) return null
  const gnn = critic.kind === 'gnn'
  const title = gnn
    ? `Learned GNN critic (${critic.checkpoint}) — combines the four per-vertex anomaly features through graph message-passing for spatially-coherent scoring.`
    : 'Heuristic critic — fixed linear blend of the four per-vertex anomaly features.'
  return (
    <span className={`chip img-guidance ${gnn ? 'chip-on' : 'chip-off'}`} title={title}>
      Critic: {gnn ? 'GNN' : 'heuristic'}
    </span>
  )
}

function VlmBadge({ vlm, usage }) {
  if (!vlm) return null
  if (vlm.backend === 'off') {
    return (
      <span className="chip img-guidance chip-off"
            title="No image-language model in the loop. Detection is topological, spectral and curvature-based — the signals that actually track the defects measured in this generator's output.">
        VLM: Off
      </span>
    )
  }
  if (!vlm.ok) {
    return (
      <span className="chip img-guidance chip-off" title={vlm.error}>
        VLM: failed
      </span>
    )
  }
  const api = vlm.backend === 'api'
  const cost = usage && usage.calls > 0 ? ` · ≈$${usage.est_cost_usd.toFixed(3)}` : ''
  const title = api
    ? `Frontier vision-language model (${vlm.model}) inspecting each render via the Anthropic API. Billed per call, capped at ${vlm.max_api_calls} calls for this job. Present to test whether view-based detection has a capability ceiling or a model-size one.`
    : `Local LLaVA (${vlm.model}) on CPU. Kept as the low-capability rung of the comparison — measured returning a constant severity regardless of input.`
  return (
    <span className={`chip img-guidance ${api ? 'chip-on' : 'chip-off'}`} title={title}>
      VLM: {api ? vlm.model : 'local'}{cost}
    </span>
  )
}

export default function LiveProgress({ live }) {
  const logRef = useRef(null)
  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight
  }, [live.log.length])

  const m = live.latest
  return (
    <div className="live">
      <div className="live-head">
        <span className={`dot ${live.status}`} />
        <span className="live-status">{live.statusText}</span>
        {m.outer_iters > 0 && live.status === 'running' && (
          <span className="live-iter">iteration {m.iteration + 1} / {m.outer_iters}</span>
        )}
        <ImageGuidanceBadge guidance={live.imageGuidance} reference={m.imageReference} />
        <SdsBadge guidance={live.imageGuidance} />
        <CriticBadge critic={live.critic} />
        <VlmBadge vlm={live.vlm} usage={live.vlmUsage} />
      </div>

      <div className="live-metrics">
        <div className="lm">
          <span className="lm-label">Loop score</span>
          <span className="lm-val">{m.loop_score != null ? m.loop_score.toFixed(3) : '—'}</span>
        </div>
        <div className="lm">
          <span className="lm-label">Components</span>
          <span className="lm-val">{m.components ?? '—'}</span>
        </div>
        <div className="lm">
          <span className="lm-label">Genus</span>
          <span className="lm-val">{m.genus != null ? m.genus.toFixed(1) : '—'}</span>
        </div>
        <div className="lm wide">
          <span className="lm-label">Hallucination severity (detector)</span>
          <SeverityBar value={m.mean_severity} />
        </div>
      </div>

      {m.top_views?.length > 0 && (
        <div className="hotspots">
          <span className="hot-label">hotspots:</span>
          {m.top_views.map((v) => (
            <span key={v.view} className="hot">
              {v.view} · {(v.severity * 100).toFixed(0)}%
            </span>
          ))}
        </div>
      )}

      <div className="log" ref={logRef}>
        {live.log.map((l, i) => (
          <div key={i} className={`log-line log-${l.kind}`}>
            <span className="log-dot">›</span> {l.text}
          </div>
        ))}
      </div>
    </div>
  )
}
