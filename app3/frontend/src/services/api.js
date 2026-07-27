/**
 * Sends audio + optional video to backend, returns prediction result + session token.
 */
export async function predictEmotion({ audioFile, videoFile }) {
  const form = new FormData()
  form.append('audio', audioFile)
  if (videoFile) form.append('video', videoFile)

  const res = await fetch('/api/predict', { method: 'POST', body: form })
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}))
    throw new Error(detail?.detail || `Prediction failed (${res.status})`)
  }
  return res.json()
}

/**
 * Generates a 3D head mesh using the session from a prior predict call.
 */
export async function generateHead({ sessionToken, gender, intensity }) {
  const form = new FormData()
  form.append('session_token', sessionToken)
  form.append('gender', gender)
  form.append('intensity', String(intensity))

  const res = await fetch('/api/generate', { method: 'POST', body: form })
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}))
    throw new Error(detail?.detail || `Generation failed (${res.status})`)
  }
  return res.json()
}

export async function checkHealth() {
  const res = await fetch('/api/health')
  return res.json()
}
