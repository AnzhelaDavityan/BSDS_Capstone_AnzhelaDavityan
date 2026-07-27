import { useState } from 'react'
import MediaUploader from './components/MediaUploader'
import PredictionResult from './components/PredictionResult'
import HeadViewer from './components/HeadViewer'
import { predictEmotion, generateHead } from './services/api'

export default function App() {
  const [files, setFiles]           = useState({ audioFile: null, videoFile: null })
  const [gender, setGender]         = useState('man')
  const [intensity, setIntensity]   = useState(0.8)
  const [predicting, setPredicting] = useState(false)
  const [generating, setGenerating] = useState(false)
  const [prediction, setPrediction] = useState(null)
  const [meshResult, setMeshResult] = useState(null)
  const [error, setError]           = useState(null)

  const handlePredict = async () => {
    if (!files.audioFile) return
    setPredicting(true)
    setError(null)
    setMeshResult(null)
    setPrediction(null)
    try {
      const result = await predictEmotion(files)
      setPrediction(result)
    } catch (e) {
      setError(e.message)
    } finally {
      setPredicting(false)
    }
  }

  const handleGenerate = async () => {
    if (!prediction) return
    setGenerating(true)
    setError(null)
    try {
      const result = await generateHead({
        sessionToken: prediction.session_token,
        gender,
        intensity,
      })
      setMeshResult(result)
    } catch (e) {
      setError(e.message)
    } finally {
      setGenerating(false)
    }
  }

  return (
    <div className="app-layout">
      <header className="app-header">
        <div className="header-title">
          <span className="title-accent">EMO</span>head
        </div>
        <div className="header-sub">
          Audiovisual Emotion Recognition · 3D Head Generation
        </div>
      </header>

      <main className="app-main">
        <aside className="controls-panel">

          <section className="control-section">
            <div className="section-label">Input</div>
            <MediaUploader onFilesChange={setFiles} />
          </section>

          <button
            className={`action-btn${predicting ? ' action-btn--loading' : ''}`}
            onClick={handlePredict}
            disabled={!files.audioFile || predicting}
          >
            {predicting ? <><span className="spinner" /> Predicting...</> : '🔍 Predict Emotion'}
          </button>

          {prediction && <PredictionResult prediction={prediction} />}

          {prediction && (
            <>
              <section className="control-section">
                <div className="section-label">Gender</div>
                <div className="gender-toggle">
                  {['man', 'woman'].map(g => (
                    <button key={g}
                      className={`gender-btn${gender === g ? ' gender-btn--active' : ''}`}
                      onClick={() => setGender(g)}>
                      {g.charAt(0).toUpperCase() + g.slice(1)}
                    </button>
                  ))}
                </div>
              </section>

              <section className="control-section">
                <div className="section-label">
                  Intensity
                  <span className="intensity-value">{(intensity * 100).toFixed(0)}%</span>
                </div>
                <div className="slider-wrapper">
                  <input type="range" className="intensity-slider"
                    min={0} max={1} step={0.01} value={intensity}
                    onChange={e => setIntensity(parseFloat(e.target.value))}
                    style={{ '--fill': `${intensity * 100}%` }} />
                </div>
                <div className="intensity-hint"><span>Neutral</span><span>Peak</span></div>
              </section>

              <button
                className={`action-btn action-btn--generate${generating ? ' action-btn--loading' : ''}`}
                onClick={handleGenerate}
                disabled={generating}
              >
                {generating ? <><span className="spinner" /> Generating...</> : '⬡ Generate Head'}
              </button>
            </>
          )}

          {error && <div className="error-banner">{error}</div>}

          {meshResult && (
            <div className="result-meta">
              <div className="meta-row">
                <span className="meta-key">Emotion</span>
                <span className="meta-val">{meshResult.emotion}</span>
              </div>
              <div className="meta-row">
                <span className="meta-key">Gender</span>
                <span className="meta-val">{meshResult.gender}</span>
              </div>
              <div className="meta-row">
                <span className="meta-key">Intensity</span>
                <span className="meta-val">{(meshResult.intensity * 100).toFixed(0)}%</span>
              </div>
            </div>
          )}
        </aside>

        <div className="viewer-column">
          <HeadViewer
            meshUrl={meshResult?.mesh_url}
            gender={gender}
            loading={generating}
          />
        </div>
      </main>
    </div>
  )
}
