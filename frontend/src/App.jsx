import { useEffect, useMemo, useState } from "react";

import {
  BACKEND_BASE_URL,
  getJobStatus,
  getKeywords,
  getSpeakerAudioClip,
  getTranscription,
  listSpeakers,
  listTranscriptions,
  searchSegments,
  summarizeTranscription,
  uploadAudio,
  deleteTranscription,
  updateSpeaker,
  deleteSpeaker,
} from "./api/client";
import AudioInputPanel from "./components/AudioInputPanel";
import EmotionTimeline from "./components/EmotionTimeline";
import KeywordsPanel from "./components/KeywordsPanel";
import SearchPanel from "./components/SearchPanel";
import SpeakerPanel from "./components/SpeakerPanel";
import SummaryPanel from "./components/SummaryPanel";
import TranscriptionPanel from "./components/TranscriptionPanel";
import ThemeToggle from "./components/ThemeToggle";

const App = () => {
  const [processing, setProcessing] = useState(false);
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem("theme") || "dark";
    } catch (e) {
      return "dark";
    }
  });
  const [searchLoading, setSearchLoading] = useState(false);
  const [summaryLoading, setSummaryLoading] = useState(false);
  const [keywordsLoading, setKeywordsLoading] = useState(false);
  const [speakerAudioLoadingId, setSpeakerAudioLoadingId] = useState("");
  const [jobStatus, setJobStatus] = useState(null);
  const [currentJobId, setCurrentJobId] = useState("");

  const [errorText, setErrorText] = useState("");
  const [activeResult, setActiveResult] = useState(null);
  const [transcriptions, setTranscriptions] = useState([]);
  const [speakers, setSpeakers] = useState([]);
  const [searchResults, setSearchResults] = useState([]);

  const [summaryText, setSummaryText] = useState("");
  const [keywordBundle, setKeywordBundle] = useState({
    keywords: [],
    entities: [],
    topics: [],
  });

  const activeTranscriptionId = activeResult?.id || "";
  const [speakerAudioPlayer] = useState(() => new Audio());

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  useEffect(() => {
    try {
      document.documentElement.setAttribute("data-theme", theme);
      localStorage.setItem("theme", theme);
    } catch (e) {
      // ignore
    }
  }, [theme]);

  const pollJobUntilDone = async (jobId) => {
    if (!jobId) {
      throw new Error("Missing job id");
    }

    while (true) {
      const status = await getJobStatus(jobId);
      setJobStatus(status);

      if (status.status === "completed") {
        return status;
      }
      if (status.status === "failed") {
        throw new Error(status.error || "Background processing failed.");
      }

      await sleep(1600);
    }
  };

  const loadCatalog = async (preferredId = "") => {
    const [loadedTranscriptions, loadedSpeakers] = await Promise.all([
      listTranscriptions(),
      listSpeakers(),
    ]);

    setTranscriptions(loadedTranscriptions);
    setSpeakers(loadedSpeakers);

    const targetId = preferredId || activeResult?.id;
    if (!targetId && loadedTranscriptions.length > 0) {
      setActiveResult(loadedTranscriptions[0]);
      return;
    }

    if (targetId) {
      const found = loadedTranscriptions.find((item) => item.id === targetId);
      if (found) {
        setActiveResult(found);
      }
    }
  };

  useEffect(() => {
    const run = async () => {
      try {
        await loadCatalog();
      } catch (error) {
        setErrorText(
          error?.response?.data?.detail || error.message || "Failed to load existing catalog.",
        );
      }
    };

    void run();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleAudioSubmit = async (file, sourceType) => {
    setProcessing(true);
    setErrorText("");
    setJobStatus(null);
    setCurrentJobId("");

    try {
      const response = await uploadAudio(file, sourceType, {
        asyncMode: true,
        fastMode: false,
        timeoutMs: 0,
      });
      if (response?.result) {
        setActiveResult(response.result);
        setSummaryText("");
        setKeywordBundle({
          keywords: response.result.keywords || [],
          entities: response.result.entities || [],
          topics: response.result.topics || [],
        });
        await loadCatalog(response.result.id);
        setProcessing(false);
        return;
      }

      if (!response?.id) {
        throw new Error("Upload accepted but job id was not returned.");
      }
      setCurrentJobId(response.id);
      setJobStatus((prev) => ({
        id: response.id,
        status: response.status || "queued",
        stage: "queued",
        message: "Job queued and waiting to start...",
        progress_percent: 1,
        processed_segments: 0,
        total_segments: 0,
        partial_raw_text: prev?.partial_raw_text || "",
        partial_corrected_text: prev?.partial_corrected_text || "",
      }));

      const done = await pollJobUntilDone(response.id);
      const transcriptionId = done.transcription_id;
      if (!transcriptionId) {
        throw new Error("Job completed without transcription id.");
      }

      const finalResult = await getTranscription(transcriptionId);
      setActiveResult(finalResult);
      setSummaryText(finalResult.summary_cache?.medium || "");
      setKeywordBundle({
        keywords: finalResult.keywords || [],
        entities: finalResult.entities || [],
        topics: finalResult.topics || [],
      });
      await loadCatalog(transcriptionId);
    } catch (error) {
      setErrorText(error?.response?.data?.detail || error.message || "Audio processing failed.");
    } finally {
      setProcessing(false);
      setCurrentJobId("");
    }
  };

  const openTranscription = async (transcriptionId) => {
    setErrorText("");
    try {
      const result = await getTranscription(transcriptionId);
      setActiveResult(result);
      setSummaryText(result.summary_cache?.medium || "");
      setKeywordBundle({
        keywords: result.keywords || [],
        entities: result.entities || [],
        topics: result.topics || [],
      });
    } catch (error) {
      setErrorText(error?.response?.data?.detail || error.message || "Unable to load transcription.");
    }
  };

  const runSearch = async ({ text, speaker, emotion, semantic }) => {
    setSearchLoading(true);
    setErrorText("");

    try {
      const payload = {
        text: text || undefined,
        speaker: speaker || undefined,
        emotion: emotion || undefined,
        semantic,
        top_k: 20,
      };

      const response = await searchSegments(payload);
      setSearchResults(response.items || []);
    } catch (error) {
      setErrorText(error?.response?.data?.detail || error.message || "Search request failed.");
    } finally {
      setSearchLoading(false);
    }
  };

  const runSummary = async (length) => {
    if (!activeTranscriptionId) {
      return;
    }

    setSummaryLoading(true);
    setErrorText("");

    try {
      const response = await summarizeTranscription(activeTranscriptionId, length, true);
      setSummaryText(response.summary || "");

      const refreshed = await getTranscription(activeTranscriptionId);
      setActiveResult(refreshed);
    } catch (error) {
      setErrorText(error?.response?.data?.detail || error.message || "Summary generation failed.");
    } finally {
      setSummaryLoading(false);
    }
  };

  const fetchKeywords = async () => {
    if (!activeTranscriptionId) {
      return;
    }

    setKeywordsLoading(true);
    setErrorText("");

    try {
      const response = await getKeywords(activeTranscriptionId);
      setKeywordBundle({
        keywords: response.keywords || [],
        entities: response.entities || [],
        topics: response.topics || [],
      });

      const refreshed = await getTranscription(activeTranscriptionId);
      setActiveResult(refreshed);
    } catch (error) {
      setErrorText(error?.response?.data?.detail || error.message || "Keyword extraction failed.");
    } finally {
      setKeywordsLoading(false);
    }
  };

  const playSpeakerAudio = async (speakerId) => {
    if (!activeTranscriptionId || !speakerId) {
      return;
    }

    setSpeakerAudioLoadingId(speakerId);
    setErrorText("");

    try {
      const response = await getSpeakerAudioClip(activeTranscriptionId, speakerId);
      if (!response?.audio_url) {
        throw new Error("Speaker audio URL was not returned.");
      }
      speakerAudioPlayer.src = `${BACKEND_BASE_URL}${response.audio_url}`;
      await speakerAudioPlayer.play();
    } catch (error) {
      setErrorText(
        error?.response?.data?.detail || error.message || "Failed to play selected speaker audio.",
      );
    } finally {
      setSpeakerAudioLoadingId("");
    }
  };

  const handleDeleteTranscription = async (transcriptionId) => {
    if (!transcriptionId) return;
    setErrorText("");
    try {
      await deleteTranscription(transcriptionId);
      // Optimistically remove from local list so UI updates immediately
      setTranscriptions((prev) => prev.filter((t) => t.id !== transcriptionId));
      if (activeTranscriptionId === transcriptionId) {
        setActiveResult(null);
        setSummaryText("");
        setKeywordBundle({ keywords: [], entities: [], topics: [] });
      }
      // Refresh catalog to ensure state matches backend
      await loadCatalog();
    } catch (error) {
      setErrorText(error?.response?.data?.detail || error.message || "Failed to delete transcription.");
    }
  };

  const handleDeleteSpeaker = async (speakerId) => {
    if (!speakerId) return;
    setErrorText("");
    try {
      await deleteSpeaker(speakerId);
      await loadCatalog();
    } catch (error) {
      setErrorText(error?.response?.data?.detail || error.message || "Failed to delete speaker.");
    }
  };

  const handleUpdateSpeaker = async (speakerId, payload) => {
    if (!speakerId) return;
    setErrorText("");
    try {
      await updateSpeaker(speakerId, payload);
      await loadCatalog();
    } catch (error) {
      setErrorText(error?.response?.data?.detail || error.message || "Failed to update speaker.");
    }
  };

  const segmentCount = useMemo(() => activeResult?.segments?.length || 0, [activeResult]);
  const livePreviewText =
    jobStatus?.partial_corrected_text || jobStatus?.partial_raw_text || "";

  return (
    <div className="app-shell">
      <header className="hero">
        <div>
          <h1>Arabic Speech Intelligence Workbench</h1>
          <p>
            React + FastAPI + Groq pipeline for ASR, speaker diarization with Big Five profiling,
            emotion detection, searchable storage, keyword spotting, and summarization.
          </p>
        </div>

        <div className="hero-stats">
          <div>
            <span>Transcriptions</span>
            <strong>{transcriptions.length}</strong>
          </div>
          <div>
            <span>Speakers</span>
            <strong>{speakers.length}</strong>
          </div>
          <div>
            <span>Segments</span>
            <strong>{segmentCount}</strong>
          </div>
        </div>
        <div className="hero-controls">
          <ThemeToggle theme={theme} setTheme={setTheme} />
        </div>
      </header>

      {processing ? <div className="top-alert">Processing audio through all modules...</div> : null}
      {processing ? (
        <section className="panel progress-panel">
          <div className="progress-head">
            <strong>{jobStatus?.stage || "starting"}</strong>
            <span>{Math.round(jobStatus?.progress_percent || 1)}%</span>
          </div>
          <p className="progress-job-id">
            Job: {jobStatus?.id || currentJobId || "creating..."} | Status: {jobStatus?.status || "queued"}
          </p>
          <div className="progress-track">
            <div
              className="progress-fill"
              style={{ width: `${Math.max(2, Math.round(jobStatus?.progress_percent || 1))}%` }}
            />
          </div>
          <p className="progress-msg">{jobStatus?.message || "Processing audio..."}</p>
          <p className="progress-meta">
            Segments: {jobStatus?.processed_segments || 0} / {jobStatus?.total_segments || 0}
          </p>
          <div className="progress-preview">
            <h4>Live Extracted Text</h4>
            <p>
              {jobStatus?.partial_corrected_text ||
                jobStatus?.partial_raw_text ||
                "Text will appear here while processing..."}
            </p>
          </div>
        </section>
      ) : null}
      {errorText ? <div className="top-alert error">{errorText}</div> : null}

      <main className="layout-grid">
        <section className="main-column">
          <AudioInputPanel onSubmit={handleAudioSubmit} processing={processing} />
          <TranscriptionPanel
            result={activeResult}
            processing={processing}
            livePreviewText={livePreviewText}
            onDelete={handleDeleteTranscription}
          />
          <EmotionTimeline segments={activeResult?.segments || []} />
          <SummaryPanel
            transcriptionId={activeTranscriptionId}
            summary={summaryText}
            onSummarize={runSummary}
            loading={summaryLoading}
          />
          <KeywordsPanel
            transcriptionId={activeTranscriptionId}
            keywordBundle={keywordBundle}
            onFetch={fetchKeywords}
            loading={keywordsLoading}
          />
        </section>

        <aside className="side-column">
          <SearchPanel
            speakers={speakers}
            results={searchResults}
            onSearch={runSearch}
            onOpenTranscription={openTranscription}
            loading={searchLoading}
          />
          <section className="panel">
            <header className="panel-header compact">
              <h2>Transcription Library</h2>
            </header>

            <div className="library-list">
              {transcriptions.length === 0 ? (
                <p className="empty-message">No transcriptions yet.</p>
              ) : (
                transcriptions.map((item) => (
                  <button
                    type="button"
                    key={item.id}
                    className={`library-item ${item.id === activeTranscriptionId ? "active" : ""}`}
                    onClick={() => openTranscription(item.id)}
                  >
                    <strong>{item.id.slice(0, 12)}</strong>
                    <span>{new Date(item.created_at).toLocaleString()}</span>
                  </button>
                ))
              )}
            </div>
          </section>
          <SpeakerPanel
            speakers={speakers}
            canPlay={Boolean(activeTranscriptionId)}
            loadingSpeakerId={speakerAudioLoadingId}
            onPlaySpeaker={playSpeakerAudio}
            onDeleteSpeaker={handleDeleteSpeaker}
            onUpdateSpeaker={handleUpdateSpeaker}
          />
        </aside>
      </main>
    </div>
  );
};

export default App;
