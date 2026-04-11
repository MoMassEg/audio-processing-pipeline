from __future__ import annotations

from functools import lru_cache
import logging

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile

from ..core.config import Settings, get_settings
from ..models.schemas import (
    KeywordsResponse,
    ProcessingJobStatus,
    SearchResponse,
    SpeakerAudioResponse,
    SpeakerProfile,
    SpeakerUpdateRequest,
    SummaryRequest,
    SummaryResponse,
    TranscriptionResult,
    UploadResponse,
)
from ..services.job_manager import ProcessingJobManager
from ..services.pipeline import AudioPipelineService


router = APIRouter(prefix="/api", tags=["audio-intelligence"])
logger = logging.getLogger(__name__)


@lru_cache
def get_pipeline() -> AudioPipelineService:
    return AudioPipelineService(get_settings())


@lru_cache
def get_job_manager() -> ProcessingJobManager:
    settings = get_settings()
    return ProcessingJobManager(get_pipeline(), settings)


@router.post("/upload", response_model=UploadResponse)
async def upload_audio(
    file: UploadFile = File(...),
    async_mode: bool | None = Query(default=None),
    fast_mode: bool = Query(default=True),
    pipeline: AudioPipelineService = Depends(get_pipeline),
    settings: Settings = Depends(get_settings),
    jobs: ProcessingJobManager = Depends(get_job_manager),
) -> UploadResponse:
    try:
        async_mode_resolved = settings.async_jobs_default if async_mode is None else async_mode
        if async_mode_resolved:
            saved_path = await pipeline.audio_input.save_upload(file, source_type="upload")
            job = jobs.create_job(file_path=saved_path, source_type="upload", fast_mode=fast_mode)
            return UploadResponse(id=job["id"], status=job["status"], result=None, transcription_id=None)

        result = await pipeline.save_and_process_upload(file, source_type="upload", fast_mode=fast_mode)
    except ValueError as exc:
        logger.warning("Upload validation failed: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Upload processing failed")
        raise HTTPException(status_code=500, detail=f"Failed to process upload: {exc}") from exc

    return UploadResponse(
        id=result["id"],
        status="completed",
        result=TranscriptionResult(**result),
        transcription_id=result["id"],
    )


@router.post("/record", response_model=UploadResponse)
async def process_recorded_audio(
    file: UploadFile = File(...),
    async_mode: bool | None = Query(default=None),
    fast_mode: bool = Query(default=True),
    pipeline: AudioPipelineService = Depends(get_pipeline),
    settings: Settings = Depends(get_settings),
    jobs: ProcessingJobManager = Depends(get_job_manager),
) -> UploadResponse:
    try:
        async_mode_resolved = settings.async_jobs_default if async_mode is None else async_mode
        if async_mode_resolved:
            saved_path = await pipeline.audio_input.save_upload(file, source_type="record")
            job = jobs.create_job(file_path=saved_path, source_type="record", fast_mode=fast_mode)
            return UploadResponse(id=job["id"], status=job["status"], result=None, transcription_id=None)

        result = await pipeline.save_and_process_upload(file, source_type="record", fast_mode=fast_mode)
    except ValueError as exc:
        logger.warning("Recording validation failed: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Recording processing failed")
        raise HTTPException(status_code=500, detail=f"Failed to process recording: {exc}") from exc

    return UploadResponse(
        id=result["id"],
        status="completed",
        result=TranscriptionResult(**result),
        transcription_id=result["id"],
    )


@router.get("/job/{job_id}", response_model=ProcessingJobStatus)
def get_job_status(
    job_id: str,
    jobs: ProcessingJobManager = Depends(get_job_manager),
) -> ProcessingJobStatus:
    item = jobs.get_job(job_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return ProcessingJobStatus(**item)


@router.get("/transcription/{transcription_id}", response_model=TranscriptionResult)
def get_transcription(
    transcription_id: str,
    pipeline: AudioPipelineService = Depends(get_pipeline),
) -> TranscriptionResult:
    result = pipeline.get_transcription(transcription_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Transcription not found")
    return TranscriptionResult(**result)


@router.get("/transcriptions", response_model=list[TranscriptionResult])
def list_transcriptions(
    pipeline: AudioPipelineService = Depends(get_pipeline),
) -> list[TranscriptionResult]:
    return [TranscriptionResult(**item) for item in pipeline.repository.list()]


@router.get("/search", response_model=SearchResponse)
def search(
    text: str | None = Query(default=None),
    speaker: str | None = Query(default=None),
    emotion: str | None = Query(default=None),
    semantic: bool = Query(default=True),
    top_k: int = Query(default=10, ge=1, le=100),
    pipeline: AudioPipelineService = Depends(get_pipeline),
) -> SearchResponse:
    rows = pipeline.search(text=text, speaker_id=speaker, emotion=emotion, semantic=semantic, top_k=top_k)
    return SearchResponse(total=len(rows), items=rows)


@router.get("/speakers", response_model=list[SpeakerProfile])
def list_speakers(pipeline: AudioPipelineService = Depends(get_pipeline)) -> list[SpeakerProfile]:
    profiles = pipeline.list_speakers()
    return [SpeakerProfile(**profile) for profile in profiles]


@router.get("/speaker/{speaker_id}", response_model=SpeakerProfile)
def get_speaker(speaker_id: str, pipeline: AudioPipelineService = Depends(get_pipeline)) -> SpeakerProfile:
    profile = pipeline.get_speaker(speaker_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Speaker not found")
    return SpeakerProfile(**profile)


@router.patch("/speaker/{speaker_id}", response_model=SpeakerProfile)
def update_speaker(
    speaker_id: str,
    payload: SpeakerUpdateRequest,
    pipeline: AudioPipelineService = Depends(get_pipeline),
) -> SpeakerProfile:
    try:
        big5 = payload.big5.dict() if payload.big5 is not None else None
        updated = pipeline.update_speaker(speaker_id, metadata=payload.metadata, big5=big5)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return SpeakerProfile(**updated)


@router.delete("/speaker/{speaker_id}")
def delete_speaker(
    speaker_id: str,
    pipeline: AudioPipelineService = Depends(get_pipeline),
) -> dict:
    try:
        pipeline.delete_speaker(speaker_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to delete speaker %s", speaker_id)
        raise HTTPException(status_code=500, detail=f"Failed to delete speaker: {exc}") from exc

    return {"deleted": speaker_id}


@router.get("/speaker-audio/{transcription_id}/{speaker_id}", response_model=SpeakerAudioResponse)
def get_speaker_audio(
    transcription_id: str,
    speaker_id: str,
    pipeline: AudioPipelineService = Depends(get_pipeline),
) -> SpeakerAudioResponse:
    try:
        payload = pipeline.build_speaker_audio_clip(transcription_id=transcription_id, speaker_id=speaker_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Speaker audio extraction failed")
        raise HTTPException(status_code=500, detail=f"Failed to build speaker audio: {exc}") from exc

    return SpeakerAudioResponse(**payload)


@router.post("/summarize", response_model=SummaryResponse)
def summarize(
    payload: SummaryRequest,
    pipeline: AudioPipelineService = Depends(get_pipeline),
) -> SummaryResponse:
    try:
        summary = pipeline.summarize(
            payload.transcription_id,
            payload.length,
            force_refresh=payload.force_refresh,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return SummaryResponse(transcription_id=payload.transcription_id, length=payload.length, summary=summary)


@router.get("/keywords/{transcription_id}", response_model=KeywordsResponse)
def keywords(
    transcription_id: str,
    pipeline: AudioPipelineService = Depends(get_pipeline),
) -> KeywordsResponse:
    try:
        info = pipeline.keywords(transcription_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return KeywordsResponse(
        transcription_id=transcription_id,
        keywords=info.get("keywords", []),
        entities=info.get("entities", []),
        topics=info.get("topics", []),
    )


@router.delete("/transcription/{transcription_id}")
def delete_transcription(
    transcription_id: str,
    pipeline: AudioPipelineService = Depends(get_pipeline),
) -> dict:
    try:
        pipeline.delete_transcription(transcription_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to delete transcription %s", transcription_id)
        raise HTTPException(status_code=500, detail=f"Failed to delete transcription: {exc}") from exc

    return {"deleted": transcription_id}
