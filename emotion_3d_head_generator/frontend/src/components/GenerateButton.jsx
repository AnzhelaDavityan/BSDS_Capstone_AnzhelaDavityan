export default function GenerateButton({ loading, onClick }) {
  return (
    <button
      className={`generate-btn ${loading ? 'generate-btn--loading' : ''}`}
      onClick={onClick}
      disabled={loading}
    >
      {loading ? (
        <>
          <span className="spinner" />
          Generating...
        </>
      ) : (
        <>
          <span className="btn-icon">⬡</span>
          Generate Head
        </>
      )}
    </button>
  )
}
