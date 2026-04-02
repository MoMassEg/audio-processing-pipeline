import { useRef, useState } from "react";

const AudioInputPanel = ({ onSubmit, processing }) => {
  const fileInputRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const streamRef = useRef(null);

  const [recording, setRecording] = useState(false);
  const [recordError, setRecordError] = useState("");

  const onFilePicked = async (event) => {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }

    await onSubmit(file, "upload");
    event.target.value = "";
  };

  const startRecording = async () => {
    setRecordError("");
    if (!navigator.mediaDevices?.getUserMedia) {
      setRecordError("Microphone access is not supported in this browser.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const chunks = [];
      const recorder = new MediaRecorder(stream, { mimeType: "audio/webm" });
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (evt) => {
        if (evt.data.size > 0) {
          chunks.push(evt.data);
        }
      };

      recorder.onstop = async () => {
        const blob = new Blob(chunks, { type: "audio/webm" });
        const file = new File([blob], `record_${Date.now()}.webm`, {
          type: "audio/webm",
        });
        await onSubmit(file, "record");
      };

      recorder.start();
      setRecording(true);
    } catch (error) {
      setRecordError(error.message || "Failed to start microphone recording.");
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    setRecording(false);
  };

  return (
    <section className="panel audio-panel">
      <header className="panel-header">
        <h2>Audio Input Module</h2>
        <p>Upload WAV/MP3/WebM or record live from your microphone.</p>
      </header>

      <div className="audio-controls">
        <button
          className="btn btn-primary"
          type="button"
          onClick={() => fileInputRef.current?.click()}
          disabled={processing}
        >
          Upload Audio
        </button>

        <button
          className={`btn ${recording ? "btn-danger" : "btn-secondary"}`}
          type="button"
          onClick={recording ? stopRecording : startRecording}
          disabled={processing}
        >
          {recording ? "Stop Recording" : "Start Recording"}
        </button>
      </div>

      <input
        ref={fileInputRef}
        type="file"
        accept=".wav,.mp3,.webm,.m4a,.ogg,audio/*"
        onChange={onFilePicked}
        hidden
      />

      {recordError ? <p className="error-text">{recordError}</p> : null}
      {recording ? <p className="status-pill">Recording in progress...</p> : null}
    </section>
  );
};

export default AudioInputPanel;
