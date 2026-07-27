const EMOTIONS = [
  { id: 'angry', label: 'Angry', emoji: '😠' },
  { id: 'disgust', label: 'Disgust', emoji: '🤢' },
  { id: 'fear', label: 'Fear', emoji: '😨' },
  { id: 'happy', label: 'Happy', emoji: '😊' },
  { id: 'neutral', label: 'Neutral', emoji: '😐' },
  { id: 'sad', label: 'Sad', emoji: '😢' },
]

export default function EmotionPanel({ selected, onChange }) {
  const toggle = (id) => {
    if (id === 'neutral') {
      onChange(['neutral'])
      return
    }

    const withoutNeutral = selected.filter((e) => e !== 'neutral')

    if (withoutNeutral.includes(id)) {
      const next = withoutNeutral.filter((e) => e !== id)
      onChange(next.length === 0 ? ['neutral'] : next)
    } else {
      onChange([...withoutNeutral, id])
    }
  }

  return (
    <div className="emotion-grid">
      {EMOTIONS.map(({ id, label, emoji }) => {
        const active = selected.includes(id)
        return (
          <button
            key={id}
            className={`emotion-pill ${active ? 'emotion-pill--active' : ''}`}
            onClick={() => toggle(id)}
            data-emotion={id}
          >
            <span className="emotion-emoji">{emoji}</span>
            <span className="emotion-label">{label}</span>
          </button>
        )
      })}
    </div>
  )
}
