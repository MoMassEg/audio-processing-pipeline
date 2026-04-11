from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    app_name: str = "Arabic Audio Intelligence API"
    api_prefix: str = "/api"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"
    groq_audio_model: str = "whisper-large-v3-turbo"
    summary_output_language: str = "ar"
    enable_llm_correction: bool = True
    enable_global_keywords: bool = True
    enable_segment_keywords: bool = False
    enable_groq_asr_fallback: bool = True
    groq_correction_batch_size: int = 24
    segment_correction_max_segments: int = 24
    enable_full_text_refine: bool = False
    groq_refine_chunk_chars: int = 18000
    groq_asr_chunk_seconds: int = 300
    async_jobs_workers: int = 1
    async_jobs_default: bool = True

    asr_model_path: Path = PROJECT_ROOT / "models" / "ASR.pt"
    emotion_model_path: Path = PROJECT_ROOT / "models" / "emotion_model.pt"
    speaker_model_path: Path = PROJECT_ROOT / "models" / "speaker_id.pt"
    speaker_stats_path: Path = PROJECT_ROOT / "models" / "stats.json"

    data_dir: Path = BACKEND_ROOT / "data"
    upload_dir: Path = data_dir / "uploads"
    transcriptions_db_path: Path = data_dir / "transcriptions.json"
    speakers_db_path: Path = data_dir / "speakers.json"
    chroma_dir: Path = data_dir / "chroma"
    speaker_clips_dir: Path = data_dir / "speaker_clips"

    speaker_match_threshold: float = 0.75
    speaker_sample_rate: int = 16000
    emotion_sample_rate: int = 22050
    max_segment_seconds: int = 10
    segment_overlap_seconds: int = 0
    min_segment_energy: float = 0.003
    fast_mode_segment_seconds: int = 20
    fast_mode_segment_overlap_seconds: int = 0
    fast_mode_skip_speaker: bool = True
    fast_mode_skip_emotion: bool = True

    def get_cors_origins(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.speaker_clips_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
