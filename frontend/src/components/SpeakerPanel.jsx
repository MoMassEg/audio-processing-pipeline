const BIG5_LABELS = [
  ["openness", "Openness"],
  ["conscientiousness", "Conscientiousness"],
  ["extraversion", "Extraversion"],
  ["agreeableness", "Agreeableness"],
  ["neuroticism", "Neuroticism"],
];

const SpeakerPanel = ({ speakers, canPlay, onPlaySpeaker, loadingSpeakerId, onDeleteSpeaker, onUpdateSpeaker }) => {
  return (
    <section className="panel speaker-panel">
      <header className="panel-header">
        <h2>Speaker Identification + Big Five</h2>
        <p>Profiles are persisted and matched with cosine similarity threshold.</p>
      </header>

      <div className="speaker-grid">
        {speakers.length === 0 ? (
          <p className="empty-message">No speakers identified yet.</p>
        ) : (
          speakers.map((speaker) => (
            <article className="speaker-card" key={speaker.speaker_id}>
              <div className="speaker-title-row">
                <div>
                  <h3>{speaker.metadata?.display_name || speaker.metadata?.name || speaker.speaker_id}</h3>
                  {speaker.metadata?.display_name || speaker.metadata?.name ? (
                    <div style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>{speaker.speaker_id}</div>
                  ) : null}
                </div>
                <span>{speaker.sample_count} samples</span>
              </div>

              <button
                className="btn btn-secondary speaker-audio-btn"
                type="button"
                disabled={!canPlay || loadingSpeakerId === speaker.speaker_id}
                onClick={() => onPlaySpeaker?.(speaker.speaker_id)}
              >
                {loadingSpeakerId === speaker.speaker_id ? "Preparing..." : "Play Speaker Audio"}
              </button>

              <div style={{ display: 'flex', gap: 8, marginTop: 8 }}>
                <button
                  type="button"
                  className="btn"
                  onClick={() => {
                    const current = speaker.metadata?.display_name || speaker.metadata?.name || "";
                    const newName = window.prompt("Display name for speaker:", current);
                    if (newName !== null) {
                      onUpdateSpeaker?.(speaker.speaker_id, { metadata: { display_name: newName } });
                    }
                  }}
                >
                  Edit
                </button>
                <button
                  type="button"
                  className="btn btn-danger"
                  onClick={() => {
                    if (window.confirm("Delete this speaker profile?")) {
                      onDeleteSpeaker?.(speaker.speaker_id);
                    }
                  }}
                >
                  Delete
                </button>
              </div>

              <div className="big5-list">
                {BIG5_LABELS.map(([key, label]) => {
                  const value = Number(speaker.big5?.[key] || 0);
                  return (
                    <div key={key} className="big5-item">
                      <span>{label}</span>
                      <div className="bar-shell">
                        <div className="bar-fill" style={{ width: `${Math.round(value * 100)}%` }} />
                      </div>
                      <strong>{Math.round(value * 100)}%</strong>
                    </div>
                  );
                })}
              </div>
            </article>
          ))
        )}
      </div>
    </section>
  );
};

export default SpeakerPanel;
