export async function generateHead({ emotions, gender, intensity }) {
  const res = await fetch('/api/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ emotions, gender, intensity }),
  })

  if (!res.ok) {
    const detail = await res.json().catch(() => ({}))
    throw new Error(detail?.detail || `Server error ${res.status}`)
  }

  const data = await res.json()

  return {
    ...data,
    mesh_url: data.mesh_url,  // already relative e.g. /api/mesh/{id}
  }
}

export async function checkHealth() {
  const res = await fetch('/api/health')
  return res.json()
}
