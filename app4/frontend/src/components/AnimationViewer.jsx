const COLORS = {
  angry: '#e74c3c', disgust: '#9b59b6', fear: '#2980b9',
  happy: '#f39c12', neutral: '#27ae60', sad: '#1abc9c',
}

function reliabilityTier(confidence, entropy, transitions, nFrames) {
  // High: confident + consistent + low entropy
  if (confidence >= 0.65 && entropy <= 0.40 && transitions <= Math.floor(nFrames * 0.15))
    return { label: 'High confidence', color: '#27ae60', tip: 'The model is consistently certain — prediction is reliable.' }
  // Low: uncertain or many shifts
  if (confidence < 0.45 || entropy > 0.65 || transitions > Math.floor(nFrames * 0.4))
    return { label: 'Low confidence', color: '#e74c3c', tip: 'High uncertainty or many dominant-emotion shifts — treat as indicative only.' }
  // Medium otherwise
  return { label: 'Moderate confidence', color: '#f39c12', tip: 'Prediction is plausible but contains some ambiguity across windows.' }
}

function ReliabilityBlock({ confidence, entropy, transitions, nFrames }) {
  const { label, color, tip } = reliabilityTier(confidence, entropy, transitions, nFrames)
  const signals = [
    {
      name: 'Confidence',
      value: `${(confidence * 100).toFixed(0)}%`,
      ok: confidence >= 0.65,
      note: confidence >= 0.65 ? 'strong dominant probability' : 'low — model is uncertain',
    },
    {
      name: 'Entropy',
      value: `${(entropy * 100).toFixed(0)}%`,
      ok: entropy <= 0.40,
      note: entropy <= 0.40 ? 'low — emotion clearly dominant' : entropy > 0.65 ? 'high — genuinely blended' : 'moderate',
    },
    {
      name: 'Window consistency',
      value: `${transitions} shift${transitions !== 1 ? 's' : ''}`,
      ok: transitions <= Math.floor(nFrames * 0.15),
      note: transitions <= Math.floor(nFrames * 0.15) ? 'stable across windows' : 'dominant emotion changes frequently',
    },
  ]

  return (
    <div style={{
      marginTop: 16, padding: '12px 14px',
      background: '#0d1117', borderRadius: 8,
      border: `1px solid ${color}44`,
    }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
        <span style={{
          width: 8, height: 8, borderRadius: '50%',
          background: color, display: 'inline-block', flexShrink: 0,
        }} />
        <span style={{ fontSize: 12, fontWeight: 600, color }}>{label}</span>
      </div>
      <p style={{ fontSize: 11, color: '#6e7681', marginBottom: 10 }}>{tip}</p>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
        {signals.map(s => (
          <div key={s.name} style={{ display: 'flex', alignItems: 'baseline', gap: 6, fontSize: 11 }}>
            <span style={{ color: s.ok ? '#27ae60' : '#e74c3c', width: 12 }}>{s.ok ? '✓' : '✗'}</span>
            <span style={{ color: '#8b949e', width: 110 }}>{s.name}</span>
            <span style={{ color: '#e6edf3', fontWeight: 600, width: 56 }}>{s.value}</span>
            <span style={{ color: '#6e7681' }}>{s.note}</span>
          </div>
        ))}
      </div>
      <p style={{ marginTop: 10, fontSize: 10, color: '#6e7681', borderTop: '1px solid #21262d', paddingTop: 8 }}>
        Model trained on acted speech (CREMA-D + RAVDESS). Confidence on natural or spontaneous speech
        is typically lower — high entropy on such audio is expected and honest, not a failure.
      </p>
    </div>
  )
}

function ProbBar({ label, value }) {
  const color = COLORS[label] || '#58a6ff'
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 7 }}>
      <span style={{ width: 58, fontSize: 12, color, fontWeight: 500 }}>{label}</span>
      <div style={{ flex: 1, height: 7, background: '#21262d', borderRadius: 4, overflow: 'hidden' }}>
        <div style={{
          width: `${value * 100}%`, height: '100%',
          background: color, borderRadius: 4,
          transition: 'width 0.4s ease',
        }} />
      </div>
      <span style={{ width: 42, fontSize: 12, color: '#8b949e', textAlign: 'right' }}>
        {(value * 100).toFixed(1)}%
      </span>
    </div>
  )
}

function StatBlock({ label, value, sub }) {
  return (
    <div style={{
      background: '#0d1117', borderRadius: 8, padding: '12px 14px',
      border: '1px solid #21262d', textAlign: 'center',
    }}>
      <div style={{ fontSize: 22, fontWeight: 700, color: '#e6edf3' }}>{value}</div>
      <div style={{ fontSize: 11, color: '#8b949e', marginTop: 2 }}>{label}</div>
      {sub && <div style={{ fontSize: 10, color: '#6e7681', marginTop: 1 }}>{sub}</div>}
    </div>
  )
}

export default function AnimationViewer({ result }) {
  if (!result) return null

  const { gif_url, strip_url, emotion, confidence, probabilities,
          mean_entropy, dominant_sequence, n_frames } = result

  const badgeColor = COLORS[emotion] || '#58a6ff'
  const transitions = dominant_sequence
    ? dominant_sequence.filter((e, i) => i > 0 && e !== dominant_sequence[i - 1]).length
    : 0
  const sortedProbs = Object.entries(probabilities).sort(([, a], [, b]) => b - a)

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20, marginTop: 20 }}>

      {/* ── Row 1: GIF + probabilities ── */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>

        {/* GIF */}
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <p className="section-title">FLAME Head Animation</p>
          <div style={{
            background: '#1c2128',
            borderRadius: 10,
            overflow: 'hidden',
            border: '1px solid #30363d',
            lineHeight: 0,
          }}>
            <img
              src={`${gif_url}?t=${Date.now()}`}
              alt="Affect animation"
              style={{ width: '100%', height: 'auto', display: 'block' }}
            />
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 8 }}>
            <StatBlock label="windows" value={n_frames} />
            <StatBlock
              label="entropy"
              value={`${(mean_entropy * 100).toFixed(0)}%`}
              sub={mean_entropy > 0.6 ? 'blended' : mean_entropy > 0.35 ? 'mixed' : 'pure'}
            />
            <StatBlock label="transitions" value={transitions} sub="dominant shifts" />
          </div>
        </div>

        {/* Probabilities */}
        <div className="card">
          <p className="section-title">Prediction</p>

          {/* Dominant emotion badge */}
          <div style={{ marginBottom: 20, display: 'flex', alignItems: 'center', gap: 12 }}>
            <span className="emotion-tag" style={{
              background: badgeColor + '22',
              color: badgeColor,
              border: `1px solid ${badgeColor}55`,
              fontSize: 16,
              padding: '6px 16px',
            }}>
              {emotion}
            </span>
            <div>
              <span style={{ fontSize: 28, fontWeight: 700 }}>{(confidence * 100).toFixed(1)}%</span>
              <span style={{ fontSize: 13, color: '#8b949e', marginLeft: 6 }}>confidence</span>
            </div>
          </div>

          {/* Probability bars */}
          <div>
            {sortedProbs.map(([emo, p]) => (
              <ProbBar key={emo} label={emo} value={p} />
            ))}
          </div>

          {/* Reliability indicators */}
          <ReliabilityBlock
            confidence={confidence}
            entropy={mean_entropy}
            transitions={transitions}
            nFrames={n_frames}
          />

          {/* Dominant sequence summary */}
          {dominant_sequence?.length > 0 && (
            <div style={{
              marginTop: 12, padding: '10px 12px',
              background: '#0d1117', borderRadius: 8,
              border: '1px solid #21262d',
            }}>
              <p style={{ fontSize: 11, color: '#6e7681', marginBottom: 6 }}>
                DOMINANT EMOTION PER WINDOW (1 → {n_frames})
              </p>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                {dominant_sequence.map((emo, i) => (
                  <span key={i} title={`Window ${i + 1}`} style={{
                    fontSize: 10, padding: '2px 7px', borderRadius: 10,
                    background: COLORS[emo] + '22', color: COLORS[emo],
                    border: `1px solid ${COLORS[emo]}44`,
                  }}>
                    {emo}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* ── Row 2: Contact strip ── */}
      {strip_url && (
        <div className="card">
          <p className="section-title" style={{ marginBottom: 12 }}>8-Keyframe Strip</p>
          <div style={{
            background: '#1c2128', borderRadius: 8,
            overflow: 'hidden', border: '1px solid #30363d', lineHeight: 0,
          }}>
            <img
              src={`${strip_url}?t=${Date.now()}`}
              alt="Keyframe strip"
              style={{ width: '100%', height: 'auto', display: 'block' }}
            />
          </div>
          <p style={{ marginTop: 8, fontSize: 11, color: '#6e7681' }}>
            8 evenly-sampled windows showing how the FLAME head expression evolves through the clip
          </p>
        </div>
      )}
    </div>
  )
}
