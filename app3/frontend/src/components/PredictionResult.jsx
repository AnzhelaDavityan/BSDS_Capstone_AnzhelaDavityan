const EMOTION_COLORS = {
  angry:   '#ef4444',
  disgust: '#84cc16',
  fear:    '#a855f7',
  happy:   '#f59e0b',
  neutral: '#64748b',
  sad:     '#3b82f6',
}

const EMOTION_EMOJI = {
  angry: '😠', disgust: '🤢', fear: '😨',
  happy: '😊', neutral: '😐', sad: '😢',
}

export default function PredictionResult({ prediction }) {
  if (!prediction) return null
  const { emotion, confidence, probabilities } = prediction
  const color = EMOTION_COLORS[emotion] || '#6366f1'

  return (
    <div className="prediction-card">
      <div className="prediction-top">
        <span className="prediction-emoji">{EMOTION_EMOJI[emotion]}</span>
        <div>
          <div className="prediction-label" style={{ color }}>
            {emotion.charAt(0).toUpperCase() + emotion.slice(1)}
          </div>
          <div className="prediction-conf">{(confidence * 100).toFixed(1)}% confidence</div>
        </div>
      </div>

      <div className="prob-bars">
        {Object.entries(probabilities)
          .sort((a, b) => b[1] - a[1])
          .map(([emo, prob]) => (
            <div key={emo} className="prob-row">
              <span className="prob-label">{emo}</span>
              <div className="prob-track">
                <div
                  className="prob-fill"
                  style={{
                    width: `${(prob * 100).toFixed(1)}%`,
                    background: EMOTION_COLORS[emo] || '#6366f1',
                  }}
                />
              </div>
              <span className="prob-pct">{(prob * 100).toFixed(1)}%</span>
            </div>
          ))}
      </div>
    </div>
  )
}
