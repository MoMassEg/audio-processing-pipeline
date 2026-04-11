from __future__ import annotations

import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
from uuid import uuid4

import numpy as np

from ..core.config import Settings
from .asr_service import ASRService
from .audio_input import AudioInputService
from .audio_preprocessor import AudioPreprocessor
from .emotion_service import EmotionService
from .groq_service import GroqService
from .repository import TranscriptionRepository
from .speaker_service import SpeakerService
from .vector_store import VectorStoreService


logger = logging.getLogger(__name__)


class AudioPipelineService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

        self.audio_input = AudioInputService(settings.upload_dir)
        self.preprocessor = AudioPreprocessor()
        self.asr = ASRService(settings.asr_model_path)
        self.speaker = SpeakerService(
            model_path=settings.speaker_model_path,
            stats_path=settings.speaker_stats_path,
            database_path=settings.speakers_db_path,
            threshold=settings.speaker_match_threshold,
        )
        self.emotion = EmotionService(
            model_path=settings.emotion_model_path,
            sample_rate=settings.emotion_sample_rate,
            duration_sec=3.0,
        )
        self.groq = GroqService(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            audio_model=settings.groq_audio_model,
            summary_output_language=settings.summary_output_language,
        )
        self.repository = TranscriptionRepository(settings.transcriptions_db_path)
        self.vector_store = VectorStoreService(settings.chroma_dir)

        self._rebuild_vector_index()

    async def save_and_process_upload(
        self,
        upload_file,
        source_type: str,
        *,
        fast_mode: bool = False,
        progress_callback: Callable[[Dict[str, Any]], None] | None = None,
    ) -> Dict[str, Any]:
        file_path = await self.audio_input.save_upload(upload_file, source_type=source_type)
        return self.process_audio_file(
            file_path=file_path,
            source_type=source_type,
            progress_callback=progress_callback,
            fast_mode=fast_mode,
        )

    def process_audio_file(
        self,
        file_path: Path,
        source_type: str,
        *,
        progress_callback: Callable[[Dict[str, Any]], None] | None = None,
        fast_mode: bool = False,
    ) -> Dict[str, Any]:
        transcript_id = uuid4().hex
        self._emit_progress(
            progress_callback,
            stage="loading_audio",
            message="Loading and preprocessing audio",
            progress_percent=2.0,
            processed_segments=0,
            total_segments=0,
        )

        audio16 = self.preprocessor.preprocess(file_path, self.settings.speaker_sample_rate)
        audio22 = self.preprocessor.preprocess(file_path, self.settings.emotion_sample_rate)

        segment_seconds = self.settings.fast_mode_segment_seconds if fast_mode else self.settings.max_segment_seconds
        segment_overlap = (
            self.settings.fast_mode_segment_overlap_seconds
            if fast_mode
            else self.settings.segment_overlap_seconds
        )

        segments16 = self.preprocessor.segment_audio(
            audio=audio16,
            sample_rate=self.settings.speaker_sample_rate,
            max_segment_seconds=segment_seconds,
            overlap_seconds=segment_overlap,
        )
        segments22 = self.preprocessor.segment_audio(
            audio=audio22,
            sample_rate=self.settings.emotion_sample_rate,
            max_segment_seconds=segment_seconds,
            overlap_seconds=segment_overlap,
        )

        if not segments16:
            raise RuntimeError("Audio preprocessing produced no segments")

        self._emit_progress(
            progress_callback,
            stage="segmenting",
            message=f"Audio segmented into {len(segments16)} chunks",
            progress_percent=7.0,
            processed_segments=0,
            total_segments=len(segments16),
        )

        segments_payload: List[Dict[str, Any]] = []

        skip_speaker = fast_mode and self.settings.fast_mode_skip_speaker
        skip_emotion = fast_mode and self.settings.fast_mode_skip_emotion
        raw_preview_parts: List[str] = []

        for source_index, seg16 in enumerate(segments16):
            seg22 = segments22[min(source_index, len(segments22) - 1)] if segments22 else None
            segment_energy = float(np.mean(np.abs(seg16.audio))) if seg16.audio.size else 0.0
            if segment_energy < self.settings.min_segment_energy:
                continue

            raw_text = ""
            speaker_data = {
                "speaker_id": "SPK_UNKNOWN",
                "similarity": 0.0,
                "big5": {
                    "openness": 0.0,
                    "conscientiousness": 0.0,
                    "extraversion": 0.0,
                    "agreeableness": 0.0,
                    "neuroticism": 0.0,
                },
            }
            emotion_data = {"label": "neutral", "confidence": 0.0, "scores": {}}

            try:
                raw_text = self.asr.transcribe(seg16.audio, self.settings.speaker_sample_rate)
            except Exception as exc:
                logger.exception("ASR failed for segment %s in %s: %s", source_index, file_path.name, exc)

            if skip_speaker:
                speaker_data = {
                    "speaker_id": "SPK_MAIN",
                    "similarity": 1.0,
                    "big5": {
                        "openness": 0.0,
                        "conscientiousness": 0.0,
                        "extraversion": 0.0,
                        "agreeableness": 0.0,
                        "neuroticism": 0.0,
                    },
                }
            else:
                try:
                    speaker_data = self.speaker.identify(seg16.audio, metadata={"source_file": file_path.name})
                except Exception as exc:
                    logger.exception("Speaker identification failed for segment %s in %s: %s", source_index, file_path.name, exc)

            if seg22 is not None and not skip_emotion:
                try:
                    emotion_data = self.emotion.predict(seg22.audio, self.settings.emotion_sample_rate)
                except Exception as exc:
                    logger.exception("Emotion prediction failed for segment %s in %s: %s", source_index, file_path.name, exc)

            segments_payload.append(
                {
                    "index": len(segments_payload),
                    "start_sec": seg16.start_sec,
                    "end_sec": seg16.end_sec,
                    "duration_sec": round(seg16.end_sec - seg16.start_sec, 3),
                    "raw_text": raw_text,
                    "corrected_text": raw_text,
                    "speaker_id": speaker_data["speaker_id"],
                    "speaker_similarity": speaker_data["similarity"],
                    "big5": speaker_data["big5"],
                    "emotion": emotion_data["label"],
                    "emotion_confidence": emotion_data["confidence"],
                    "emotion_scores": emotion_data["scores"],
                    "keywords": [],
                }
            )

            if raw_text:
                raw_preview_parts.append(raw_text)
            processed_count = len(segments_payload)
            progress = 7.0 + (processed_count / max(1, len(segments16))) * 60.0
            self._emit_progress(
                progress_callback,
                stage="extracting_text",
                message="Extracting text from audio segments",
                progress_percent=progress,
                processed_segments=processed_count,
                total_segments=len(segments16),
                partial_raw_text=" ".join(raw_preview_parts[-12:]).strip(),
                partial_corrected_text="",
            )

        if not segments_payload and segments16:
            # Guarantee at least one segment result for very low-energy clips.
            fallback = segments16[0]
            segments_payload.append(
                {
                    "index": 0,
                    "start_sec": fallback.start_sec,
                    "end_sec": fallback.end_sec,
                    "duration_sec": round(fallback.end_sec - fallback.start_sec, 3),
                    "raw_text": "",
                    "corrected_text": "",
                    "speaker_id": "SPK_UNKNOWN",
                    "speaker_similarity": 0.0,
                    "big5": {
                        "openness": 0.0,
                        "conscientiousness": 0.0,
                        "extraversion": 0.0,
                        "agreeableness": 0.0,
                        "neuroticism": 0.0,
                    },
                    "emotion": "neutral",
                    "emotion_confidence": 0.0,
                    "emotion_scores": {},
                    "keywords": [],
                }
            )

        raw_texts = [seg.get("raw_text", "") for seg in segments_payload]
        if not self._has_meaningful_text(raw_texts):
            self._emit_progress(
                progress_callback,
                stage="fallback_asr",
                message="Primary ASR returned no text, trying fallback transcription",
                progress_percent=72.0,
                processed_segments=len(segments_payload),
                total_segments=len(segments16),
                partial_raw_text=" ".join(raw_texts[-12:]).strip(),
                partial_corrected_text="",
            )
            fallback_text = self._fallback_full_audio_transcription(file_path)
            if fallback_text:
                distributed = self._split_text_for_segments(fallback_text, len(segments_payload))
                for idx, seg in enumerate(segments_payload):
                    seg["raw_text"] = distributed[idx] if idx < len(distributed) else ""
                raw_texts = [seg.get("raw_text", "") for seg in segments_payload]

        corrected_texts = raw_texts
        should_segment_correct = (
            self.settings.enable_llm_correction
            and len(segments_payload) <= max(1, int(self.settings.segment_correction_max_segments))
        )
        if should_segment_correct:
            self._emit_progress(
                progress_callback,
                stage="post_processing",
                message="Applying Arabic post-processing",
                progress_percent=80.0,
                processed_segments=len(segments_payload),
                total_segments=len(segments16),
                partial_raw_text=" ".join(raw_texts[-12:]).strip(),
                partial_corrected_text="",
            )
            try:
                corrected_texts = self.groq.correct_arabic_text_batch(
                    raw_texts,
                    batch_size=self.settings.groq_correction_batch_size,
                )
            except Exception as exc:
                logger.exception("Batch text correction failed for %s: %s", file_path.name, exc)
                corrected_texts = raw_texts
        elif self.settings.enable_llm_correction:
            self._emit_progress(
                progress_callback,
                stage="post_processing",
                message="Skipping per-segment correction for speed on long audio",
                progress_percent=80.0,
                processed_segments=len(segments_payload),
                total_segments=len(segments16),
                partial_raw_text=" ".join(raw_texts[-12:]).strip(),
                partial_corrected_text="",
            )

        for idx, seg in enumerate(segments_payload):
            corrected = corrected_texts[idx] if idx < len(corrected_texts) else seg.get("raw_text", "")
            seg["corrected_text"] = corrected
            if self.settings.enable_segment_keywords:
                seg["keywords"] = self.groq.quick_keywords(corrected or seg.get("raw_text", ""), limit=6)

        full_raw = " ".join(seg["raw_text"] for seg in segments_payload if seg.get("raw_text")).strip()
        full_corrected = " ".join(seg["corrected_text"] for seg in segments_payload if seg.get("corrected_text")).strip()
        if self.settings.enable_llm_correction and self.settings.enable_full_text_refine and (full_corrected or full_raw):
            self._emit_progress(
                progress_callback,
                stage="organizing_text",
                message="Organizing final Arabic transcript for readability",
                progress_percent=88.0,
                processed_segments=len(segments_payload),
                total_segments=len(segments16),
                partial_raw_text=" ".join(raw_texts[-12:]).strip(),
                partial_corrected_text=full_corrected[-500:] if full_corrected else "",
            )
            try:
                refined = self.groq.refine_transcript_text(
                    full_corrected or full_raw,
                    chunk_chars=self.settings.groq_refine_chunk_chars,
                )
                if refined and refined.strip():
                    full_corrected = refined.strip()
            except Exception as exc:
                logger.exception("Full transcript refinement failed for %s: %s", file_path.name, exc)

        self._emit_progress(
            progress_callback,
            stage="finalizing",
            message="Building final transcript",
            progress_percent=92.0,
            processed_segments=len(segments_payload),
            total_segments=len(segments16),
            partial_raw_text=" ".join(raw_texts[-12:]).strip(),
            partial_corrected_text=full_corrected[-800:] if full_corrected else "",
        )
        keyword_bundle = {"keywords": [], "entities": [], "topics": []}
        if self.settings.enable_global_keywords:
            try:
                keyword_bundle = self.groq.extract_keywords(full_corrected or full_raw)
            except Exception as exc:
                logger.exception("Global keyword extraction failed for %s: %s", file_path.name, exc)
                keyword_bundle = {"keywords": [], "entities": [], "topics": []}
        else:
            keyword_bundle["keywords"] = self.groq.quick_keywords(full_corrected or full_raw, limit=12)
            keyword_bundle["topics"] = keyword_bundle["keywords"][:3]

        record = {
            "id": transcript_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "completed",
            "source_type": source_type,
            "fast_mode": bool(fast_mode),
            "audio_file": file_path.name,
            "audio_url": f"/uploads/{file_path.name}",
            "full_raw_text": full_raw,
            "full_corrected_text": full_corrected,
            "segments": segments_payload,
            "keywords": keyword_bundle.get("keywords", []),
            "entities": keyword_bundle.get("entities", []),
            "topics": keyword_bundle.get("topics", []),
            "summary_cache": {},
        }

        self.repository.upsert(record)
        self.vector_store.upsert_segments(transcript_id, segments_payload)
        self._emit_progress(
            progress_callback,
            stage="completed",
            message="Processing complete",
            progress_percent=100.0,
            processed_segments=len(segments_payload),
            total_segments=len(segments_payload),
            partial_raw_text=full_raw,
            partial_corrected_text=full_corrected,
        )
        return record

    def get_transcription(self, transcription_id: str) -> Dict[str, Any] | None:
        return self.repository.get(transcription_id)

    def list_speakers(self) -> List[Dict[str, Any]]:
        return self.speaker.list_speakers()

    def get_speaker(self, speaker_id: str) -> Dict[str, Any] | None:
        return self.speaker.get_speaker(speaker_id)

    def search(
        self,
        text: str | None = None,
        speaker_id: str | None = None,
        emotion: str | None = None,
        semantic: bool = True,
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        if semantic:
            return self.vector_store.query(text=text, top_k=top_k, speaker_id=speaker_id, emotion=emotion)
        return self.repository.search(text=text, speaker_id=speaker_id, emotion=emotion)

    def summarize(self, transcription_id: str, length: str, force_refresh: bool = True) -> str:
        record = self.repository.get(transcription_id)
        if record is None:
            raise KeyError(f"Transcription '{transcription_id}' not found")

        cache = record.setdefault("summary_cache", {})
        cache_key = f"{length}:{self.settings.summary_output_language}"
        if (not force_refresh) and cache_key in cache and cache[cache_key]:
            return cache[cache_key]

        source_text = (record.get("full_corrected_text") or "").strip()
        if not source_text:
            source_text = (record.get("full_raw_text") or "").strip()

        summary = self.groq.summarize(
            record.get("segments", []),
            length=length,
            source_text=source_text,
        )
        cache[cache_key] = summary
        # Keep old UI compatibility that reads summary_cache.medium directly.
        cache[length] = summary
        self.repository.upsert(record)
        return summary

    def keywords(self, transcription_id: str) -> Dict[str, List[str]]:
        record = self.repository.get(transcription_id)
        if record is None:
            raise KeyError(f"Transcription '{transcription_id}' not found")

        if record.get("keywords"):
            return {
                "keywords": record.get("keywords", []),
                "entities": record.get("entities", []),
                "topics": record.get("topics", []),
            }

        text = record.get("full_corrected_text") or record.get("full_raw_text", "")
        if self.settings.enable_global_keywords:
            bundle = self.groq.extract_keywords(text)
        else:
            quick = self.groq.quick_keywords(text, limit=12)
            bundle = {"keywords": quick, "entities": [], "topics": quick[:3]}
        record["keywords"] = bundle.get("keywords", [])
        record["entities"] = bundle.get("entities", [])
        record["topics"] = bundle.get("topics", [])
        self.repository.upsert(record)
        return bundle

    def delete_transcription(self, transcription_id: str) -> None:
        record = self.repository.get(transcription_id)
        if record is None:
            raise KeyError(f"Transcription '{transcription_id}' not found")

        # Remove vectors from vector store
        try:
            self.vector_store.delete_transcription(transcription_id)
        except Exception as exc:
            logger.exception("Vector store deletion failed for %s: %s", transcription_id, exc)

        # Remove stored audio file
        try:
            audio_file = record.get("audio_file", "")
            if audio_file:
                source_audio_path = self.settings.upload_dir / audio_file
                if source_audio_path.exists():
                    source_audio_path.unlink()
        except Exception as exc:
            logger.warning("Failed to delete audio file for %s: %s", transcription_id, exc)

        # Remove any speaker clip files
        try:
            for path in self.settings.speaker_clips_dir.glob(f"{transcription_id}_*"):
                try:
                    path.unlink()
                except Exception:
                    pass
        except Exception as exc:
            logger.warning("Failed to prune speaker clips for %s: %s", transcription_id, exc)

        # Remove record from repository
        self.repository.delete(transcription_id)

    def delete_speaker(self, speaker_id: str) -> None:
        profile = self.speaker.get_speaker(speaker_id)
        if profile is None:
            raise KeyError(f"Speaker '{speaker_id}' not found")

        try:
            self.speaker.database.delete_profile(speaker_id)
        except Exception as exc:
            logger.exception("Failed to delete speaker profile %s: %s", speaker_id, exc)

        try:
            self.vector_store.delete_by_speaker(speaker_id)
        except Exception as exc:
            logger.exception("Vector store delete by speaker failed for %s: %s", speaker_id, exc)

        try:
            for path in self.settings.speaker_clips_dir.glob(f"*_{speaker_id}.wav"):
                try:
                    path.unlink()
                except Exception:
                    pass
        except Exception as exc:
            logger.warning("Failed to prune speaker clips for %s: %s", speaker_id, exc)

    def update_speaker(self, speaker_id: str, metadata: Dict[str, str] | None = None, big5: Dict[str, float] | None = None) -> Dict[str, Any]:
        profile = self.speaker.get_speaker(speaker_id)
        if profile is None:
            raise KeyError(f"Speaker '{speaker_id}' not found")
        try:
            updated = self.speaker.database.update_profile(speaker_id, metadata=metadata, big5=big5)
        except Exception as exc:
            logger.exception("Failed to update speaker %s: %s", speaker_id, exc)
            raise
        return updated

    def _rebuild_vector_index(self) -> None:
        for record in self.repository.list():
            self.vector_store.upsert_segments(record["id"], record.get("segments", []))

    def build_speaker_audio_clip(self, transcription_id: str, speaker_id: str) -> Dict[str, Any]:
        record = self.repository.get(transcription_id)
        if record is None:
            raise KeyError(f"Transcription '{transcription_id}' not found")

        audio_file_name = record.get("audio_file", "")
        source_audio_path = self.settings.upload_dir / audio_file_name
        if not source_audio_path.exists():
            raise FileNotFoundError(f"Source audio file not found: {source_audio_path}")

        matching = [seg for seg in record.get("segments", []) if seg.get("speaker_id") == speaker_id]
        if not matching:
            raise KeyError(f"No segments found for speaker '{speaker_id}'")

        audio = self.preprocessor.load_audio(source_audio_path, sample_rate=self.settings.speaker_sample_rate)
        clip_audio = self._concat_speaker_segments(
            audio=audio,
            sample_rate=self.settings.speaker_sample_rate,
            ranges=[(float(seg.get("start_sec", 0.0)), float(seg.get("end_sec", 0.0))) for seg in matching],
        )
        if clip_audio.size == 0:
            raise RuntimeError("Unable to build speaker clip (empty output)")

        filename = f"{transcription_id}_{speaker_id}.wav"
        output_path = self.settings.speaker_clips_dir / filename
        self._write_wav(output_path, clip_audio, self.settings.speaker_sample_rate)

        return {
            "transcription_id": transcription_id,
            "speaker_id": speaker_id,
            "audio_url": f"/speaker_clips/{filename}",
            "duration_sec": round(len(clip_audio) / self.settings.speaker_sample_rate, 3),
        }

    def _fallback_full_audio_transcription(self, file_path: Path) -> str:
        # 1) Try local ASR model in path mode.
        try:
            local_text = self.asr.transcribe_file(file_path=file_path, sample_rate=self.settings.speaker_sample_rate)
            if local_text and local_text.strip():
                return local_text.strip()
        except Exception as exc:
            logger.warning("Local file-level ASR fallback failed for %s: %s", file_path.name, exc)

        # 2) Optional Groq Whisper fallback (1 API call per file).
        if self.settings.enable_groq_asr_fallback:
            try:
                groq_text = self.groq.transcribe_audio_file(file_path=file_path, language="ar")
                if groq_text and groq_text.strip():
                    return groq_text.strip()
            except Exception as exc:
                logger.warning("Groq ASR fallback failed for %s: %s", file_path.name, exc)

            # 3) Chunked Groq ASR fallback for long or rejected files.
            try:
                chunked = self._fallback_chunked_groq_asr(file_path)
                if chunked:
                    return chunked
            except Exception as exc:
                logger.warning("Chunked Groq ASR fallback failed for %s: %s", file_path.name, exc)

        return ""

    def _fallback_chunked_groq_asr(self, file_path: Path) -> str:
        chunk_seconds = max(30, int(self.settings.groq_asr_chunk_seconds))
        sample_rate = self.settings.speaker_sample_rate

        audio = self.preprocessor.load_audio(file_path, sample_rate=sample_rate)
        if audio.size == 0:
            return ""

        chunk_samples = chunk_seconds * sample_rate
        if chunk_samples <= 0:
            return ""

        texts: List[str] = []
        for start in range(0, len(audio), chunk_samples):
            end = min(len(audio), start + chunk_samples)
            chunk = audio[start:end]
            if chunk.size == 0:
                continue

            # Skip near-silent chunks.
            if float(np.mean(np.abs(chunk))) < max(self.settings.min_segment_energy * 0.6, 0.001):
                continue

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                temp_path = Path(tmp.name)
            try:
                self._write_wav(temp_path, chunk.astype(np.float32), sample_rate)
                text = self.groq.transcribe_audio_file(file_path=temp_path, language="ar")
                if text and text.strip():
                    texts.append(text.strip())
            finally:
                temp_path.unlink(missing_ok=True)

        return " ".join(texts).strip()

    @staticmethod
    def _has_meaningful_text(raw_texts: List[str]) -> bool:
        valid_count = 0
        for text in raw_texts:
            clean = (text or "").strip()
            if not clean:
                continue
            # Ignore obvious backend status strings as non-transcription.
            if clean.startswith("[ASR model"):
                continue
            valid_count += 1
        return valid_count > 0

    @staticmethod
    def _split_text_for_segments(text: str, count: int) -> List[str]:
        if count <= 0:
            return []
        clean = " ".join((text or "").split())
        if not clean:
            return [""] * count
        if count == 1:
            return [clean]

        words = clean.split(" ")
        if len(words) <= count:
            chunks = words + [""] * (count - len(words))
            return chunks[:count]

        per_chunk = max(1, len(words) // count)
        chunks: List[str] = []
        start = 0
        for i in range(count):
            if i == count - 1:
                piece = words[start:]
            else:
                piece = words[start : start + per_chunk]
            chunks.append(" ".join(piece).strip())
            start += per_chunk
        return chunks

    @staticmethod
    def _concat_speaker_segments(audio: np.ndarray, sample_rate: int, ranges: List[Tuple[float, float]]) -> np.ndarray:
        if audio.size == 0:
            return np.array([], dtype=np.float32)

        pieces: List[np.ndarray] = []
        gap = np.zeros(int(0.08 * sample_rate), dtype=np.float32)

        for start_sec, end_sec in ranges:
            start = max(0, int(start_sec * sample_rate))
            end = min(len(audio), int(end_sec * sample_rate))
            if end <= start:
                continue
            clip = audio[start:end]
            if clip.size == 0:
                continue
            pieces.append(clip.astype(np.float32))
            pieces.append(gap)

        if not pieces:
            return np.array([], dtype=np.float32)

        merged = np.concatenate(pieces).astype(np.float32)
        # Remove final trailing gap.
        if merged.size > gap.size and np.allclose(merged[-gap.size :], 0.0):
            merged = merged[: -gap.size]
        return merged

    @staticmethod
    def _write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
        try:
            import soundfile as sf

            sf.write(str(path), audio, sample_rate)
            return
        except Exception:
            pass

        import wave

        pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(pcm.tobytes())

    @staticmethod
    def _emit_progress(
        callback: Callable[[Dict[str, Any]], None] | None,
        **payload: Any,
    ) -> None:
        if callback is None:
            return
        try:
            callback(payload)
        except Exception:
            # Progress reporting must never break processing.
            return
