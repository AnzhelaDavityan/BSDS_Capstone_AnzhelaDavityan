import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer,
} from 'recharts'

const COLORS = {
  angry: '#e74c3c', disgust: '#9b59b6', fear: '#2980b9',
  happy: '#f39c12', neutral: '#27ae60', sad: '#1abc9c',
}
const EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad']

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null
  const sorted = [...payload].sort((a, b) => b.value - a.value)
  return (
    <div style={{
      background: '#1c2128', border: '1px solid #30363d',
      borderRadius: 8, padding: '10px 14px', fontSize: 12,
    }}>
      <p style={{ color: '#8b949e', marginBottom: 6 }}>Window {label}</p>
      {sorted.map(e => (
        <div key={e.dataKey} style={{ display: 'flex', justifyContent: 'space-between', gap: 16, color: e.color }}>
          <span>{e.dataKey}</span>
          <span style={{ fontWeight: 600 }}>{(e.value * 100).toFixed(1)}%</span>
        </div>
      ))}
    </div>
  )
}

export default function AffectTimeline({ frames }) {
  if (!frames?.length) return null

  const data = frames.map((f, i) => ({ window: i + 1, ...f }))
  const dominant = EMOTIONS.reduce((best, e) =>
    frames.reduce((s, f) => s + f[e], 0) > frames.reduce((s, f) => s + f[best], 0) ? e : best
  , 'neutral')

  return (
    <div className="card" style={{ marginTop: 20 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 16 }}>
        <div>
          <p className="section-title">Affect Trajectory  e(t)</p>
          <p style={{ fontSize: 13, color: '#8b949e' }}>
            P(emotion) across {frames.length} time windows through the audio clip
          </p>
          <p style={{ fontSize: 11, color: '#6e7681', marginTop: 4, maxWidth: 460 }}>
            Each <strong style={{ color: '#8b949e' }}>window</strong> is a 4-second slice of your audio —
            Window 1 = beginning of clip, Window {frames.length} = end of clip.
            FusionV5 runs independently on each slice, producing a real emotion trajectory over time.
          </p>
        </div>
        <div style={{ fontSize: 12, color: '#8b949e', textAlign: 'right', flexShrink: 0, marginLeft: 16 }}>
          overall dominant<br />
          <span style={{ color: COLORS[dominant], fontWeight: 600, fontSize: 15 }}>{dominant}</span>
        </div>
      </div>

      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: -10 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#21262d" vertical={false} />
          <XAxis
            dataKey="window"
            tick={{ fill: '#8b949e', fontSize: 11 }}
            tickLine={false}
            axisLine={{ stroke: '#30363d' }}
            label={{ value: 'Window', position: 'insideBottomRight', offset: -4, fill: '#6e7681', fontSize: 11 }}
          />
          <YAxis
            domain={[0, 1]}
            tick={{ fill: '#8b949e', fontSize: 11 }}
            tickLine={false}
            axisLine={false}
            tickFormatter={v => `${Math.round(v * 100)}%`}
          />
          <Tooltip content={<CustomTooltip />} />
          <Legend
            wrapperStyle={{ fontSize: 12, paddingTop: 8 }}
            formatter={(value) => <span style={{ color: COLORS[value] }}>{value}</span>}
          />
          {EMOTIONS.map(emo => (
            <Line
              key={emo}
              type="monotone"
              dataKey={emo}
              stroke={COLORS[emo]}
              strokeWidth={emo === dominant ? 2.5 : 1.5}
              strokeOpacity={emo === dominant ? 1 : 0.6}
              dot={false}
              activeDot={{ r: 4, strokeWidth: 0 }}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
