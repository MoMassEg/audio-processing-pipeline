import { useEffect, useState } from "react";

import PlaybackSync from "./PlaybackSync";

const formatDisplayText = (value) => {
  const text = (value || "").toString().trim();
  if (!text) {
    return "";
  }
  return text
    .replace(/\s+/g, " ")
    .replace(/([.\u061F!])\s+/g, "$1\n")
    .trim();
};

const TranscriptionPanel = ({ result, processing = false, livePreviewText = "", onDelete }) => {
  const [visibleCount, setVisibleCount] = useState(0);

  useEffect(() => {
    if (!result?.segments?.length) {
      setVisibleCount(0);
      return;
    }

    setVisibleCount(1);
    const timer = setInterval(() => {
      setVisibleCount((current) => {
        if (current >= result.segments.length) {
          clearInterval(timer);
          return current;
        }
        return current + 1;
      });
    }, 400);

    return () => clearInterval(timer);
  }, [result]);

  if (!result) {
    return (
      <section className="panel transcription-panel">
        <header className="panel-header">
          <h2>ASR + Post Processing Output</h2>
          <p>
            {processing
              ? "Extracting text from audio..."
              : "Upload or record an audio file to start transcription."}
          </p>
        </header>
        {processing ? (
          <div className="transcript-live-preview">
            <h3>Live Transcript Preview</h3>
            <p>{livePreviewText || "Text will appear here while processing..."}</p>
          </div>
        ) : null}
      </section>
    );
  }

  const visibleSegments = result.segments.slice(0, visibleCount);
  const rawText = formatDisplayText(result.full_raw_text);
  const correctedText = formatDisplayText(result.full_corrected_text);

  return (
    <section className="panel transcription-panel">
      <header className="panel-header">
        <div style={{display: 'flex', justifyContent: 'space-between', alignItems: 'center'}}>
          <div>
            <h2>Real-Time Transcription View</h2>
            <p>ID: {result.id}</p>
          </div>
          {onDelete ? (
            <div>
              <button
                className="btn btn-danger delete-btn"
                onClick={() => {
                  if (window.confirm("Delete this transcription? This cannot be undone.")) {
                    onDelete(result.id);
                  }
                }}
                type="button"
              >
                Delete
              </button>
            </div>
          ) : null}
        </div>
      </header>

      <PlaybackSync result={result} />

      <div className="transcript-comparison">
        <div className="transcript-summary">
          <h3>Raw ASR Text</h3>
          <p className="transcript-main-text" dir="auto">
            {rawText || "No raw ASR text generated yet."}
          </p>
        </div>

        <div className="transcript-summary transcript-summary-post">
          <h3>Post-Processed Text</h3>
          <p className="transcript-main-text transcript-main-text-post" dir="auto">
            {correctedText || "No post-processed text generated yet."}
          </p>
        </div>
      </div>

      <div className="segments-toolbar">
        <h3>Segment Details</h3>
        <span>
          Showing {visibleSegments.length} / {result.segments.length}
        </span>
      </div>

      <div className="segments-scroll">
        <div className="segments-grid">
          {visibleSegments.map((segment) => (
            <article key={`${segment.index}_${segment.start_sec}`} className="segment-card">
              <div className="segment-headline">
                <strong>{segment.speaker_id}</strong>
                <span>
                  {segment.start_sec.toFixed(2)}s - {segment.end_sec.toFixed(2)}s
                </span>
              </div>

              <p className="segment-text">
                <strong>Raw ASR:</strong>{" "}
                <span dir="auto" className="segment-text-value">
                  {formatDisplayText(segment.raw_text) || "-"}
                </span>
              </p>
              <p className="segment-text segment-text-post">
                <strong>Post-Processed:</strong>{" "}
                <span dir="auto" className="segment-text-value">
                  {formatDisplayText(segment.corrected_text) || "-"}
                </span>
              </p>

              <div className="segment-tags">
                <span className="tag">Emotion: {segment.emotion}</span>
                <span className="tag">Confidence: {(segment.emotion_confidence * 100).toFixed(1)}%</span>
              </div>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
};

export default TranscriptionPanel;
