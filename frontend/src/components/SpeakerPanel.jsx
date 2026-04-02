const BIG5_LABELS = [
  ["openness", "Openness"],
  ["conscientiousness", "Conscientiousness"],
  ["extraversion", "Extraversion"],
  ["agreeableness", "Agreeableness"],
  ["neuroticism", "Neuroticism"],
];

const SpeakerPanel = ({ speakers, canPlay, onPlaySpeaker, loadingSpeakerId }) => {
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
                <h3>{speaker.speaker_id}</h3>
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
