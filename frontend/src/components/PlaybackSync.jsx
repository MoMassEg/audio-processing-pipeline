import { useMemo, useRef, useState } from "react";

import { BACKEND_BASE_URL } from "../api/client";

const PlaybackSync = ({ result }) => {
  const audioRef = useRef(null);
  const [currentTime, setCurrentTime] = useState(0);
  const stopAtRef = useRef(null);

  const audioUrl = useMemo(() => {
    if (!result?.audio_url) {
      return "";
    }
    return `${BACKEND_BASE_URL}${result.audio_url}`;
  }, [result]);

  const activeSegment = useMemo(() => {
    if (!result?.segments?.length) {
      return -1;
    }

    return result.segments.findIndex(
      (seg) => currentTime >= seg.start_sec && currentTime <= seg.end_sec,
    );
  }, [currentTime, result]);

  const jumpToSegment = (start, end) => {
    if (!audioRef.current) {
      return;
    }
    stopAtRef.current = Number.isFinite(end) ? end : null;
    audioRef.current.currentTime = start;
    void audioRef.current.play();
  };

  if (!result) {
    return null;
  }

  return (
    <section className="panel playback-panel">
      <header className="panel-header compact">
        <h3>Audio Playback + Timestamp Sync</h3>
      </header>

      <audio
        ref={audioRef}
        controls
        src={audioUrl}
        preload="metadata"
        onTimeUpdate={(event) => {
          const now = event.currentTarget.currentTime;
          setCurrentTime(now);
          if (stopAtRef.current !== null && now >= stopAtRef.current) {
            event.currentTarget.pause();
            stopAtRef.current = null;
          }
        }}
        onPause={() => {
          stopAtRef.current = null;
        }}
      />

      <div className="segment-sync-list">
        {result.segments.map((segment, index) => (
          <button
            key={`${segment.index}_${segment.start_sec}`}
            className={`segment-chip ${activeSegment === index ? "active" : ""}`}
            type="button"
            onClick={() => jumpToSegment(segment.start_sec, segment.end_sec)}
          >
            <span>{segment.speaker_id}</span>
            <span>
              {segment.start_sec.toFixed(1)}s - {segment.end_sec.toFixed(1)}s
            </span>
          </button>
        ))}
      </div>
    </section>
  );
};

export default PlaybackSync;
