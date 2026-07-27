const BASE = '/api'

export async function animateAffect({ audioFile, videoFile }) {
  const form = new FormData()
  form.append('audio', audioFile)
  if (videoFile) form.append('video', videoFile)

  const res = await fetch(`${BASE}/animate`, { method: 'POST', body: form })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err?.detail || `Server error (${res.status})`)
  }
  return res.json()
}

export async function checkHealth() {
  const res = await fetch(`${BASE}/health`)
  return res.json()
}
