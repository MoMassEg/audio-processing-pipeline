# Arabic Audio Intelligence App

Fullstack app with:
- Frontend: React (Vite)
- Backend: FastAPI
- LLM: Groq (for Arabic correction, summarization, keyword/entity/topic extraction)
- Models loaded from `/models`:
  - `ASR.pt`
  - `emotion_model.pt`
  - `speaker_id.pt`

## Features Implemented

- Audio upload and microphone recording (wav/mp3/webm/m4a/ogg)
- Audio preprocessing:
  - amplitude normalization
  - optional noise reduction
  - silence trimming
  - segmentation
  - dual sample-rate preparation (16k for speaker/asr, 22050 for emotion)
- ASR module wrapper for `ASR.pt`
- Speaker diarization + Big Five personality inference
- Emotion detection with CNN+BiLSTM+attention architecture
- Groq post-processing (minimal Arabic correction + punctuation without paraphrasing)
- ChromaDB-backed vector indexing/search (with in-memory fallback)
- Search by text/speaker/emotion + semantic similarity
- Summarization module
- Keyword spotting / NER / topic extraction
- Speaker profile persistence with cosine matching threshold
- React dashboard for all modules

## Folder Structure

- `backend/` FastAPI backend
- `frontend/` React app
- `models/` your trained model checkpoints

## Backend Setup

```bash
cd backend
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Set your Groq key in `backend/.env`:

```env
GROQ_API_KEY=YOUR_KEY
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_AUDIO_MODEL=whisper-large-v3-turbo
SUMMARY_OUTPUT_LANGUAGE=ar
ENABLE_CHROMA=false
ENABLE_LLM_CORRECTION=true
ENABLE_GLOBAL_KEYWORDS=true
ENABLE_SEGMENT_KEYWORDS=false
ENABLE_GROQ_ASR_FALLBACK=true
GROQ_CORRECTION_BATCH_SIZE=24
ENABLE_FULL_TEXT_REFINE=false
GROQ_ASR_CHUNK_SECONDS=300
ASYNC_JOBS_WORKERS=1
ASYNC_JOBS_DEFAULT=true
MAX_SEGMENT_SECONDS=10
SEGMENT_OVERLAP_SECONDS=0
MIN_SEGMENT_ENERGY=0.003
FAST_MODE_SEGMENT_SECONDS=20
FAST_MODE_SEGMENT_OVERLAP_SECONDS=0
FAST_MODE_SKIP_SPEAKER=true
FAST_MODE_SKIP_EMOTION=true
```

If you want persistent ChromaDB indexing, set `ENABLE_CHROMA=true`.
For lowest API usage and fastest processing, keep `ENABLE_SEGMENT_KEYWORDS=false`.

Run backend:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Frontend Setup

```bash
cd frontend
npm install
copy .env.example .env
npm run dev
```

Frontend defaults to `http://localhost:5173` and backend to `http://localhost:8000`.

## API Endpoints

- `POST /api/upload` Upload audio file
- `POST /api/record` Process recorded audio blob/file
- `GET /api/job/{job_id}` Get background processing progress/status
- `GET /api/transcription/{id}` Get transcription by id
- `GET /api/transcriptions` List transcriptions
- `GET /api/search` Search with text/speaker/emotion/semantic filters
- `GET /api/speakers` List identified speakers
- `GET /api/speaker/{id}` Get speaker profile and Big Five
- `GET /api/speaker-audio/{transcription_id}/{speaker_id}` Get concatenated audio for one speaker
- `POST /api/summarize` Generate summary for transcription
- `GET /api/keywords/{id}` Get keywords/entities/topics

For long audio (for example 1 hour), call upload/record in async mode:
- `POST /api/upload?async_mode=true&fast_mode=true`
- Poll `GET /api/job/{job_id}` until status is `completed`, then load `transcription_id`.

## Notes

- `speaker_id.pt` loader follows your declared architecture and supports `stats.json` normalization if present.
- `emotion_model.pt` loader expects the checkpoint format you provided (`model_state_dict`, `feat_mean`, `feat_std`, `emotions`).
- ASR wrapper supports multiple model interfaces and degrades safely if runtime dependencies or model interfaces differ.
- If PyTorch/librosa/chromadb/sentence-transformers are unavailable, the app falls back to safe heuristics to keep API responses functional.
