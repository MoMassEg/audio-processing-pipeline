from __future__ import annotations

import copy
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict
from uuid import uuid4

from ..core.config import Settings
from .pipeline import AudioPipelineService


logger = logging.getLogger(__name__)


class ProcessingJobManager:
    def __init__(self, pipeline: AudioPipelineService, settings: Settings) -> None:
        self.pipeline = pipeline
        self.settings = settings

        self._lock = threading.RLock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(settings.async_jobs_workers)))

    def create_job(self, file_path: Path, source_type: str, fast_mode: bool) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        job_id = uuid4().hex
        payload = {
            "id": job_id,
            "status": "queued",
            "stage": "queued",
            "message": "Job created",
            "progress_percent": 0.0,
            "source_type": source_type,
            "fast_mode": bool(fast_mode),
            "created_at": now,
            "updated_at": now,
            "started_at": None,
            "completed_at": None,
            "transcription_id": None,
            "processed_segments": 0,
            "total_segments": 0,
            "partial_raw_text": "",
            "partial_corrected_text": "",
            "error": None,
            "audio_file": file_path.name,
        }

        with self._lock:
            self._jobs[job_id] = payload

        self._executor.submit(self._run_job, job_id, file_path, source_type, bool(fast_mode))
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> Dict[str, Any] | None:
        with self._lock:
            item = self._jobs.get(job_id)
            if item is None:
                return None
            return copy.deepcopy(item)

    def _run_job(self, job_id: str, file_path: Path, source_type: str, fast_mode: bool) -> None:
        self._update_job(
            job_id,
            status="processing",
            stage="initializing",
            message="Starting audio processing",
            progress_percent=1.0,
            started_at=datetime.now(timezone.utc).isoformat(),
            error=None,
        )

        def progress_callback(update: Dict[str, Any]) -> None:
            safe_update = {
                "status": "processing",
                "stage": update.get("stage", "processing"),
                "message": update.get("message", "Processing audio"),
                "progress_percent": float(update.get("progress_percent", 0.0)),
                "processed_segments": int(update.get("processed_segments", 0)),
                "total_segments": int(update.get("total_segments", 0)),
                "partial_raw_text": str(update.get("partial_raw_text", "")),
                "partial_corrected_text": str(update.get("partial_corrected_text", "")),
            }
            self._update_job(job_id, **safe_update)

        try:
            result = self.pipeline.process_audio_file(
                file_path=file_path,
                source_type=source_type,
                progress_callback=progress_callback,
                fast_mode=fast_mode,
            )
        except Exception as exc:
            logger.exception("Background job %s failed", job_id)
            self._update_job(
                job_id,
                status="failed",
                stage="failed",
                message="Processing failed",
                progress_percent=100.0,
                completed_at=datetime.now(timezone.utc).isoformat(),
                error=str(exc),
            )
            return

        self._update_job(
            job_id,
            status="completed",
            stage="completed",
            message="Audio processed successfully",
            progress_percent=100.0,
            completed_at=datetime.now(timezone.utc).isoformat(),
            transcription_id=result.get("id"),
            partial_raw_text=result.get("full_raw_text", ""),
            partial_corrected_text=result.get("full_corrected_text", ""),
        )

    def _update_job(self, job_id: str, **updates: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.update(updates)
            job["updated_at"] = datetime.now(timezone.utc).isoformat()
