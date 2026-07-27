const OPTIONS = [
  { value: 'man', label: 'Man' },
  { value: 'woman', label: 'Woman' },
]

export default function GenderSelector({ value, onChange }) {
  return (
    <div className="gender-toggle">
      {OPTIONS.map(({ value: v, label }) => (
        <button
          key={v}
          className={`gender-btn ${value === v ? 'gender-btn--active' : ''}`}
          onClick={() => onChange(v)}
        >
          {label}
        </button>
      ))}
    </div>
  )
}
