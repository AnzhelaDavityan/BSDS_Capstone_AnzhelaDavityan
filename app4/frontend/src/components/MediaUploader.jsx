import { useRef, useState } from 'react'

export default function MediaUploader({ onFiles, disabled }) {
  const audioRef = useRef()
  const videoRef = useRef()
  const [audio, setAudio] = useState(null)
  const [video, setVideo] = useState(null)
  const [dragging, setDragging] = useState(false)

  const update = (a, v) => { onFiles({ audioFile: a, videoFile: v }) }

  const pickAudio = (e) => {
    const f = e.target.files[0]; if (!f) return
    setAudio(f); update(f, video)
  }
  const pickVideo = (e) => {
    const f = e.target.files[0]; if (!f) return
    setVideo(f); update(audio, f)
  }

  const onDrop = (e) => {
    e.preventDefault(); setDragging(false)
    const files = [...e.dataTransfer.files]
    const a = files.find(f => /audio|\.wav$|\.mp3$|\.flac$|\.ogg$|\.m4a$/i.test(f.type + f.name))
    const v = files.find(f => /video|\.mp4$|\.webm$|\.mov$/i.test(f.type + f.name))
    if (a) { setAudio(a); update(a, video) }
    if (v) { setVideo(v); update(audio || a, v) }
  }

  return (
    <div
      onDragOver={e => { e.preventDefault(); setDragging(true) }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
      style={{
        border: `2px dashed ${dragging ? '#58a6ff' : '#30363d'}`,
        borderRadius: 12,
        padding: '28px 24px',
        background: dragging ? '#161b2e' : '#161b22',
        transition: 'all .2s',
        textAlign: 'center',
      }}
    >
      <div style={{ fontSize: 36, marginBottom: 10 }}>🎙️</div>
      <p style={{ color: '#8b949e', fontSize: 14, marginBottom: 18 }}>
        Drop your audio clip here (video optional) — or browse below
      </p>

      <div style={{ display: 'flex', gap: 10, justifyContent: 'center', flexWrap: 'wrap' }}>
        <button className="btn btn-primary" disabled={disabled}
          onClick={() => audioRef.current.click()}>
          {audio ? `✓ ${audio.name}` : '+ Audio file'}
        </button>
        <button className="btn btn-ghost" disabled={disabled}
          onClick={() => videoRef.current.click()}>
          {video ? `✓ ${video.name}` : '+ Video (optional)'}
        </button>
      </div>

      <input ref={audioRef} type="file" accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a" onChange={pickAudio} />
      <input ref={videoRef} type="file" accept="video/*,.mp4,.webm,.mov" onChange={pickVideo} />

      {audio && (
        <p style={{ marginTop: 14, fontSize: 12, color: '#58a6ff' }}>
          {audio.name}{video ? ` + ${video.name}` : ' (audio only)'}
        </p>
      )}
    </div>
  )
}
