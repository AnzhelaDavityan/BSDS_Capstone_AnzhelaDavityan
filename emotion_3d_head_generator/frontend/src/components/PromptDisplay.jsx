import { useState } from 'react'

export default function PromptDisplay({ prompt }) {
  const [expanded, setExpanded] = useState(false)

  if (!prompt) return null

  const preview = prompt.length > 180 ? prompt.slice(0, 180) + '…' : prompt

  return (
    <div className="prompt-display">
      <div className="prompt-header">
        <span className="prompt-label">Generated Conditioning Prompt</span>
        <button
          className="prompt-toggle"
          onClick={() => setExpanded((v) => !v)}
        >
          {expanded ? 'Collapse' : 'Expand'}
        </button>
      </div>
      <div className={`prompt-body ${expanded ? 'prompt-body--expanded' : ''}`}>
        {expanded ? prompt : preview}
      </div>
    </div>
  )
}
