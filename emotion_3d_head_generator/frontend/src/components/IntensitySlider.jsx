export default function IntensitySlider({ value, onChange }) {
  return (
    <div className="slider-wrapper">
      <input
        type="range"
        className="intensity-slider"
        min={0}
        max={1}
        step={0.01}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        style={{ '--fill': `${value * 100}%` }}
      />
      <div className="slider-stops">
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <div
            key={v}
            className={`slider-stop ${value >= v ? 'slider-stop--filled' : ''}`}
          />
        ))}
      </div>
    </div>
  )
}
