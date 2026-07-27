import { useRef, useState } from 'react'

export default function MediaUploader({ onFilesChange }) {
  const audioRef = useRef()
  const videoRef = useRef()
  const [audioName, setAudioName] = useState(null)
  const [videoName, setVideoName] = useState(null)

  const handleAudio = (e) => {
    const f = e.target.files[0]
    if (!f) return
    setAudioName(f.name)
    onFilesChange(prev => ({ ...prev, audioFile: f }))
  }

  const handleVideo = (e) => {
    const f = e.target.files[0]
    if (!f) return
    setVideoName(f.name)
    onFilesChange(prev => ({ ...prev, videoFile: f }))
  }

  return (
    <div className="uploader">
      <div className="upload-row">
        <button className="upload-btn" onClick={() => audioRef.current.click()}>
          <span className="upload-icon">🎤</span>
          {audioName ? <span className="upload-filename">{audioName}</span> : 'Upload Audio'}
        </button>
        <input
          ref={audioRef}
          type="file"
          accept="audio/*"
          style={{ display: 'none' }}
          onChange={handleAudio}
        />
      </div>

      <div className="upload-row">
        <button className="upload-btn upload-btn--optional" onClick={() => videoRef.current.click()}>
          <span className="upload-icon">🎬</span>
          {videoName ? <span className="upload-filename">{videoName}</span> : 'Upload Video (optional)'}
        </button>
        <input
          ref={videoRef}
          type="file"
          accept="video/*"
          style={{ display: 'none' }}
          onChange={handleVideo}
        />
        <span className="optional-tag">optional</span>
      </div>
    </div>
  )
}
