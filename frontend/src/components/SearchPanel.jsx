import { useState } from "react";

const SearchPanel = ({ speakers, results, onSearch, onOpenTranscription, loading }) => {
  const [text, setText] = useState("");
  const [speaker, setSpeaker] = useState("");
  const [emotion, setEmotion] = useState("");
  const [semantic, setSemantic] = useState(true);

  const submit = async (event) => {
    event.preventDefault();
    await onSearch({ text, speaker, emotion, semantic });
  };

  return (
    <section className="panel search-panel">
      <header className="panel-header">
        <h2>Search & Retrieval</h2>
        <p>Filter by text, speaker, emotion, and semantic similarity.</p>
      </header>

      <form className="search-form" onSubmit={submit}>
        <input
          value={text}
          onChange={(event) => setText(event.target.value)}
          placeholder="Keyword or phrase"
        />

        <select value={speaker} onChange={(event) => setSpeaker(event.target.value)}>
          <option value="">All Speakers</option>
          {speakers.map((item) => (
            <option key={item.speaker_id} value={item.speaker_id}>
              {item.speaker_id}
            </option>
          ))}
        </select>

        <select value={emotion} onChange={(event) => setEmotion(event.target.value)}>
          <option value="">All Emotions</option>
          {[
            "neutral",
            "calm",
            "happy",
            "sad",
            "angry",
            "fearful",
            "disgust",
            "surprised",
          ].map((item) => (
            <option key={item} value={item}>
              {item}
            </option>
          ))}
        </select>

        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={semantic}
            onChange={(event) => setSemantic(event.target.checked)}
          />
          Semantic Search
        </label>

        <button className="btn btn-primary" type="submit" disabled={loading}>
          {loading ? "Searching..." : "Search"}
        </button>
      </form>

      <div className="search-results">
        {results.length === 0 ? (
          <p className="empty-message">No search results yet.</p>
        ) : (
          results.map((item) => (
            <button
              key={`${item.transcription_id}_${item.segment_index}`}
              type="button"
              className="search-hit"
              onClick={() => onOpenTranscription(item.transcription_id)}
            >
              <div>
                <strong>{item.transcription_id}</strong>
                <p>{item.corrected_text || item.raw_text || "No text"}</p>
              </div>
              <div className="hit-meta">
                <span>{item.speaker_id}</span>
                <span>{item.emotion}</span>
                <span>{item.score.toFixed(3)}</span>
              </div>
            </button>
          ))
        )}
      </div>
    </section>
  );
};

export default SearchPanel;
