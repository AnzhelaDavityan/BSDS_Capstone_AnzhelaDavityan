import { useState } from 'react'
import EmotionPanel from './components/EmotionPanel'
import GenderSelector from './components/GenderSelector'
import IntensitySlider from './components/IntensitySlider'
import GenerateButton from './components/GenerateButton'
import HeadViewer from './components/HeadViewer'
import PromptDisplay from './components/PromptDisplay'
import { generateHead } from './services/api'

export default function App() {
  const [selectedEmotions, setSelectedEmotions] = useState(['neutral'])
  const [gender, setGender] = useState('man')
  const [intensity, setIntensity] = useState(0.5)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  const handleGenerate = async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await generateHead({
        emotions: selectedEmotions,
        gender,
        intensity,
      })
      setResult(data)
    } catch (err) {
      setError(err.message || 'Generation failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app-layout">
      <header className="app-header">
        <div className="header-title">
          <span className="title-accent">EMO</span>diffhead
        </div>
        <div className="header-sub">
          Continuous Emotion Control · 3D Head Generation
        </div>
      </header>

      <main className="app-main">
        <aside className="controls-panel">
          <section className="control-section">
            <div className="section-label">Emotion</div>
            <EmotionPanel
              selected={selectedEmotions}
              onChange={setSelectedEmotions}
            />
          </section>

          <section className="control-section">
            <div className="section-label">Gender</div>
            <GenderSelector value={gender} onChange={setGender} />
          </section>

          <section className="control-section">
            <div className="section-label">
              Intensity
              <span className="intensity-value">
                {(intensity * 100).toFixed(0)}%
              </span>
            </div>
            <IntensitySlider value={intensity} onChange={setIntensity} />
            <div className="intensity-hint">
              <span>Neutral</span>
              <span>Peak</span>
            </div>
          </section>

          <GenerateButton loading={loading} onClick={handleGenerate} />

          {error && <div className="error-banner">{error}</div>}

          {result && (
            <div className="result-meta">
              <div className="meta-row">
                <span className="meta-key">Emotions</span>
                <span className="meta-val">
                  {result.emotions.join(' + ')}
                </span>
              </div>
              <div className="meta-row">
                <span className="meta-key">Gender</span>
                <span className="meta-val">{result.gender}</span>
              </div>
              <div className="meta-row">
                <span className="meta-key">Intensity</span>
                <span className="meta-val">
                  {(result.intensity * 100).toFixed(0)}%
                </span>
              </div>
            </div>
          )}
        </aside>

        <div className="viewer-column">
          <HeadViewer
            meshUrl={result?.mesh_url}
            gender={gender}
            loading={loading}
          />
          {result && <PromptDisplay prompt={result.prompt} />}
        </div>
      </main>
    </div>
  )
}
