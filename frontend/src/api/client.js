import axios from "axios";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api";

export const BACKEND_BASE_URL = API_BASE_URL.replace(/\/api\/?$/, "");

const client = axios.create({
  baseURL: API_BASE_URL,
  timeout: 300000,
});

export const uploadAudio = async (file, sourceType, options = {}) => {
  const endpoint = sourceType === "record" ? "/record" : "/upload";
  const payload = new FormData();
  payload.append("file", file);
  const params = {
    async_mode: options.asyncMode ?? true,
    fast_mode: options.fastMode ?? true,
  };
  const { data } = await client.post(endpoint, payload, {
    params,
    timeout: options.timeoutMs ?? 0,
    headers: { "Content-Type": "multipart/form-data" },
  });
  return data;
};

export const getJobStatus = async (jobId) => {
  const { data } = await client.get(`/job/${jobId}`);
  return data;
};

export const getTranscription = async (id) => {
  const { data } = await client.get(`/transcription/${id}`);
  return data;
};

export const listTranscriptions = async () => {
  const { data } = await client.get("/transcriptions");
  return data;
};

export const deleteTranscription = async (transcriptionId) => {
  const { data } = await client.delete(`/transcription/${transcriptionId}`);
  return data;
};

export const searchSegments = async (params) => {
  const { data } = await client.get("/search", { params });
  return data;
};

export const listSpeakers = async () => {
  const { data } = await client.get("/speakers");
  return data;
};

export const getSpeaker = async (id) => {
  const { data } = await client.get(`/speaker/${id}`);
  return data;
};

export const getSpeakerAudioClip = async (transcriptionId, speakerId) => {
  const { data } = await client.get(`/speaker-audio/${transcriptionId}/${speakerId}`);
  return data;
};

export const updateSpeaker = async (speakerId, payload) => {
  const { data } = await client.patch(`/speaker/${speakerId}`, payload);
  return data;
};

export const deleteSpeaker = async (speakerId) => {
  const { data } = await client.delete(`/speaker/${speakerId}`);
  return data;
};

export const summarizeTranscription = async (transcriptionId, length, forceRefresh = true) => {
  const { data } = await client.post("/summarize", {
    transcription_id: transcriptionId,
    length,
    force_refresh: forceRefresh,
  });
  return data;
};

export const getKeywords = async (transcriptionId) => {
  const { data } = await client.get(`/keywords/${transcriptionId}`);
  return data;
};
