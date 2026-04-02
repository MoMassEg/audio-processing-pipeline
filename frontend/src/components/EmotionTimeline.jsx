const EMOTION_COLORS = {
  neutral: "#577590",
  calm: "#4d908e",
  happy: "#43aa8b",
  sad: "#277da1",
  angry: "#f94144",
  fearful: "#f3722c",
  disgust: "#90be6d",
  surprised: "#f9c74f",
};

const EmotionTimeline = ({ segments }) => {
  if (!segments?.length) {
    return (
      <section className="panel emotion-panel">
        <header className="panel-header">
          <h2>Emotion Timeline</h2>
        </header>
        <p className="empty-message">No emotion data yet.</p>
      </section>
    );
  }

  const totalDuration = Math.max(segments[segments.length - 1].end_sec, 0.1);

  return (
    <section className="panel emotion-panel">
      <header className="panel-header compact">
        <h2>Emotion Timeline / Chart</h2>
      </header>

      <div className="timeline-track">
        {segments.map((segment) => {
          const width = Math.max(5, ((segment.end_sec - segment.start_sec) / totalDuration) * 100);
          const color = EMOTION_COLORS[segment.emotion] || "#577590";

          return (
            <div
              key={`${segment.index}_${segment.start_sec}`}
              className="timeline-block"
              style={{ width: `${width}%`, background: color }}
              title={`${segment.emotion} (${(segment.emotion_confidence * 100).toFixed(1)}%)`}
            >
              <span>{segment.emotion}</span>
            </div>
          );
        })}
      </div>

      <div className="timeline-legend">
        {Object.entries(EMOTION_COLORS).map(([emotion, color]) => (
          <div key={emotion} className="legend-item">
            <span className="legend-dot" style={{ background: color }} />
            <span>{emotion}</span>
          </div>
        ))}
      </div>
    </section>
  );
};

export default EmotionTimeline;
