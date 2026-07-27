import { useState } from 'react'
import MediaUploader from './components/MediaUploader'
import AffectTimeline from './components/AffectTimeline'
import AnimationViewer from './components/AnimationViewer'
import { animateAffect } from './services/api'

const PIPELINE_STEPS = [
  { icon: '🎙️', label: 'Upload audio clip',           detail: '+ optional video' },
  { icon: '🔄', label: 'Sliding-window inference',    detail: '20 windows × FusionV5' },
  { icon: '🧠', label: 'Affect trajectory  e(t)',     detail: 'continuous 6-dim probabilities' },
  { icon: '🗿', label: 'FLAME head animation',        detail: 'blended AU per frame' },
]

function PipelineStep({ icon, label, detail, active }) {
  return (
    <div style={{
      display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 4,
      opacity: active ? 1 : 0.45, transition: 'opacity .3s',
    }}>
      <div style={{
        width: 44, height: 44, borderRadius: '50%',
        background: active ? '#1f3a5f' : '#21262d',
        border: `2px solid ${active ? '#58a6ff' : '#30363d'}`,
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        fontSize: 20, transition: 'all .3s',
      }}>
        {icon}
      </div>
      <span style={{ fontSize: 12, fontWeight: 600, color: active ? '#e6edf3' : '#8b949e', textAlign: 'center' }}>
        {label}
      </span>
      <span style={{ fontSize: 10, color: '#6e7681', textAlign: 'center' }}>{detail}</span>
    </div>
  )
}

function Divider() {
  return (
    <div style={{ flex: 1, height: 2, background: '#21262d', alignSelf: 'center', marginBottom: 24 }} />
  )
}

export default function App() {
  const [files,   setFiles]   = useState({ audioFile: null, videoFile: null })
  const [loading, setLoading] = useState(false)
  const [result,  setResult]  = useState(null)
  const [error,   setError]   = useState(null)

  const step = loading ? 2 : result ? 4 : files.audioFile ? 1 : 0

  const handleAnalyze = async () => {
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const r = await animateAffect(files)
      setResult(r)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div style={{ maxWidth: 960, margin: '0 auto', padding: '36px 20px 60px' }}>

      {/* ── Header ── */}
      <div style={{ textAlign: 'center', marginBottom: 36 }}>
        <div style={{
          display: 'inline-block', fontSize: 11, fontWeight: 600,
          color: '#58a6ff', background: '#1f3a5f33', border: '1px solid #1f6feb44',
          padding: '4px 14px', borderRadius: 20, marginBottom: 14, letterSpacing: '0.6px',
        }}>
          CAPSTONE · RQ4 · Continuous Affect State
        </div>
        <h1 style={{ fontSize: 30, fontWeight: 700, marginBottom: 10, lineHeight: 1.2 }}>
          Continuous Affect Animator
        </h1>
        <p style={{ color: '#8b949e', fontSize: 15, maxWidth: 540, margin: '0 auto' }}>
          Upload a speech clip and watch a FLAME 3D head animate frame-by-frame,
          driven by the continuous probability vector  e(t) — not a single hard label.
        </p>
      </div>

      {/* ── Pipeline indicator ── */}
      <div style={{ display: 'flex', alignItems: 'flex-start', gap: 8, marginBottom: 32 }}>
        {PIPELINE_STEPS.map((s, i) => (
          <>
            <PipelineStep key={i} {...s} active={i <= step} />
            {i < PIPELINE_STEPS.length - 1 && <Divider key={`d${i}`} />}
          </>
        ))}
      </div>

      {/* ── Upload ── */}
      <MediaUploader onFiles={setFiles} disabled={loading} />

      {/* ── Action button ── */}
      <div style={{ marginTop: 16, textAlign: 'center' }}>
        <button
          className="btn btn-primary"
          disabled={!files.audioFile || loading}
          onClick={handleAnalyze}
          style={{ fontSize: 15, padding: '13px 40px', borderRadius: 10 }}
        >
          {loading
            ? <><span style={{ animation: 'spin 1s linear infinite', display:'inline-block' }}>⏳</span> Animating…</>
            : '▶  Analyze & Animate'}
        </button>
      </div>

      {/* ── Loading state ── */}
      {loading && (
        <div className="card" style={{ marginTop: 20, textAlign: 'center' }}>
          <div style={{ fontSize: 13, color: '#58a6ff', marginBottom: 6, fontWeight: 600 }}>
            Running pipeline…
          </div>
          <div style={{ fontSize: 12, color: '#8b949e', lineHeight: 1.8 }}>
            Step 1 — Sliding-window inference (20 passes through FusionV5)<br />
            Step 2 — Rendering 20 FLAME frames via EGL (GPU)<br />
            Step 3 — Building animated GIF + keyframe strip<br />
            <span style={{ color: '#6e7681' }}>Typical runtime: 2–5 minutes</span>
          </div>
        </div>
      )}

      {/* ── Error ── */}
      {error && (
        <div style={{
          marginTop: 20, padding: '14px 18px',
          background: '#3d1a1a', border: '1px solid #e74c3c55',
          borderRadius: 10, color: '#e74c3c', fontSize: 14,
        }}>
          ⚠ {error}
        </div>
      )}

      {/* ── Results ── */}
      {result && (
        <>
          <div style={{
            marginTop: 36, marginBottom: 4, paddingBottom: 12,
            borderBottom: '1px solid #21262d',
          }}>
            <h2 style={{ fontSize: 18, fontWeight: 600 }}>Results</h2>
            <p style={{ fontSize: 13, color: '#8b949e', marginTop: 4 }}>
              Emotion detected: <strong style={{ color: '#e6edf3' }}>{result.emotion}</strong> ·{' '}
              {result.n_frames} windows · mean entropy {(result.mean_entropy * 100).toFixed(1)}%
            </p>
          </div>
          <AffectTimeline frames={result.frames} />
          <AnimationViewer result={result} />
        </>
      )}

      {/* ── Footer ── */}
      <div style={{
        marginTop: 52, paddingTop: 20, borderTop: '1px solid #21262d',
        textAlign: 'center', fontSize: 12, color: '#6e7681', lineHeight: 1.8,
      }}>
        Capstone · Neural Modeling of Continuous Affective States · Anzhela Davityan
        <br />
        Model: <span style={{ color: '#8b949e' }}>FusionV5</span>
        <span style={{ color: '#30363d', margin: '0 6px' }}>·</span>
        83.9% test accuracy on CREMA-D + RAVDESS (acted emotional speech benchmark)
        <span style={{ color: '#30363d', margin: '0 6px' }}>·</span>
        <span style={{ color: '#6e7681' }}>accuracy on natural speech will differ</span>
        <span style={{ color: '#30363d', margin: '0 6px' }}>·</span>
        3D head: <span style={{ color: '#8b949e' }}>FLAME 2023</span>
      </div>

      <style>{`
        @keyframes spin { to { transform: rotate(360deg); } }
      `}</style>
    </div>
  )
}
