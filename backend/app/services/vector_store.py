from __future__ import annotations

import logging
import os
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .text_embedding_service import TextEmbeddingService


logger = logging.getLogger(__name__)


class VectorStoreService:
    def __init__(self, persist_dir: Path, collection_name: str = "audio_segments") -> None:
        self.persist_dir = persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.embedding_service = TextEmbeddingService()
        self._memory_index: Dict[str, Dict[str, Any]] = {}

        self.client = None
        self.collection = None
        self.enable_chroma = self._bool_env("ENABLE_CHROMA", default=False)

        if self.enable_chroma:
            try:
                # Best-effort suppression for noisy telemetry output in some Chroma installs.
                os.environ.setdefault("ANONYMIZED_TELEMETRY", "FALSE")
                os.environ.setdefault(
                    "CHROMA_PRODUCT_TELEMETRY_IMPL",
                    "chromadb.telemetry.product.null.NullProductTelemetry",
                )

                chromadb = import_module("chromadb")
                chroma_config = import_module("chromadb.config")
                settings_cls = getattr(chroma_config, "Settings", None)

                if settings_cls is not None:
                    settings = settings_cls(anonymized_telemetry=False)
                    self.client = chromadb.PersistentClient(path=str(self.persist_dir), settings=settings)
                else:
                    self.client = chromadb.PersistentClient(path=str(self.persist_dir))
                self.collection = self.client.get_or_create_collection(name=collection_name)
            except Exception as exc:
                logger.warning("Chroma initialization failed, using in-memory vector index only: %s", exc)
                self.client = None
                self.collection = None
        else:
            logger.info("Chroma disabled (ENABLE_CHROMA=false); using in-memory semantic index.")

    def upsert_segments(self, transcription_id: str, segments: List[Dict[str, Any]]) -> None:
        if not segments:
            return

        ids: List[str] = []
        docs: List[str] = []
        metas: List[Dict[str, Any]] = []

        for seg in segments:
            seg_id = f"{transcription_id}_{seg.get('index', 0)}"
            text = seg.get("corrected_text") or seg.get("raw_text") or ""
            meta = {
                "transcription_id": transcription_id,
                "segment_index": int(seg.get("index", 0)),
                "start_sec": float(seg.get("start_sec", 0.0)),
                "end_sec": float(seg.get("end_sec", 0.0)),
                "speaker_id": seg.get("speaker_id", ""),
                "emotion": seg.get("emotion", "neutral"),
                "raw_text": seg.get("raw_text", ""),
                "corrected_text": seg.get("corrected_text", ""),
            }

            ids.append(seg_id)
            docs.append(text)
            metas.append(meta)

        embeddings = self.embedding_service.embed_texts(docs)

        for i, seg_id in enumerate(ids):
            self._memory_index[seg_id] = {
                "id": seg_id,
                "document": docs[i],
                "metadata": metas[i],
                "embedding": np.array(embeddings[i], dtype=np.float32),
            }

        if self.collection is not None:
            self.collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)

    def query(
        self,
        text: str | None = None,
        top_k: int = 10,
        speaker_id: str | None = None,
        emotion: str | None = None,
    ) -> List[Dict[str, Any]]:
        candidates = []
        for item in self._memory_index.values():
            meta = item["metadata"]
            if speaker_id and meta.get("speaker_id") != speaker_id:
                continue
            if emotion and meta.get("emotion") != emotion:
                continue
            candidates.append(item)

        if not candidates:
            return []

        if text and text.strip():
            query_vec = np.array(self.embedding_service.embed_text(text), dtype=np.float32)
        else:
            query_vec = None

        scored: List[Dict[str, Any]] = []
        for item in candidates:
            if query_vec is None:
                score = 1.0
            else:
                emb = item["embedding"]
                score = float(np.dot(query_vec, emb) / (np.linalg.norm(query_vec) * np.linalg.norm(emb) + 1e-8))

            meta = item["metadata"]
            scored.append(
                {
                    "transcription_id": meta["transcription_id"],
                    "segment_index": int(meta["segment_index"]),
                    "score": score,
                    "start_sec": float(meta["start_sec"]),
                    "end_sec": float(meta["end_sec"]),
                    "raw_text": meta.get("raw_text", ""),
                    "corrected_text": meta.get("corrected_text", ""),
                    "speaker_id": meta.get("speaker_id", ""),
                    "emotion": meta.get("emotion", "neutral"),
                }
            )

        scored.sort(key=lambda row: row["score"], reverse=True)
        return scored[: max(1, top_k)]

    @staticmethod
    def _bool_env(name: str, default: bool = False) -> bool:
        value = os.getenv(name)
        if value is None:
            return default
        return value.strip().lower() in {"1", "true", "yes", "on"}

    def delete_transcription(self, transcription_id: str) -> None:
        # Compute ids to remove from vector index
        try:
            keys = [k for k in list(self._memory_index.keys()) if k.startswith(f"{transcription_id}_")]
        except Exception:
            keys = []

        # Remove from in-memory index
        try:
            for k in keys:
                self._memory_index.pop(k, None)
        except Exception:
            logger.exception("Failed to prune in-memory index for %s", transcription_id)

        # Remove from persistent collection if available
        if self.collection is not None:
            try:
                if keys:
                    try:
                        self.collection.delete(ids=keys)
                        return
                    except Exception:
                        # Fallback to metadata-based deletion
                        try:
                            self.collection.delete(where={"transcription_id": transcription_id})
                            return
                        except Exception:
                            logger.warning("Chroma delete failed for transcription %s", transcription_id)
            except Exception:
                logger.exception("Failed to delete transcription vectors for %s", transcription_id)

                def delete_by_speaker(self, speaker_id: str) -> None:
                    # Remove from in-memory index
                    try:
                        keys = [k for k, v in list(self._memory_index.items()) if v.get("metadata", {}).get("speaker_id") == speaker_id]
                        for k in keys:
                            self._memory_index.pop(k, None)
                    except Exception:
                        logger.exception("Failed to prune in-memory index for speaker %s", speaker_id)

                    # Remove from persistent collection if available
                    if self.collection is not None:
                        try:
                            try:
                                self.collection.delete(where={"speaker_id": speaker_id})
                            except Exception:
                                logger.warning("Chroma delete by speaker failed for %s", speaker_id)
                        except Exception:
                            logger.exception("Failed to delete speaker vectors for %s", speaker_id)
