from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


class TranscriptionRepository:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text(json.dumps({"items": {}}, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_db(self) -> Dict[str, Any]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {"items": {}}

    def _save_db(self, db: Dict[str, Any]) -> None:
        self.path.write_text(json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8")

    def upsert(self, record: Dict[str, Any]) -> None:
        db = self._load_db()
        db.setdefault("items", {})[record["id"]] = record
        self._save_db(db)

    def get(self, transcription_id: str) -> Dict[str, Any] | None:
        db = self._load_db()
        return db.get("items", {}).get(transcription_id)

    def list(self) -> List[Dict[str, Any]]:
        db = self._load_db()
        items = list(db.get("items", {}).values())
        items.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return items

    def delete(self, transcription_id: str) -> None:
        db = self._load_db()
        items = db.get("items", {})
        if transcription_id in items:
            del items[transcription_id]
            db["items"] = items
            self._save_db(db)

    def search(
        self,
        text: str | None = None,
        speaker_id: str | None = None,
        emotion: str | None = None,
    ) -> List[Dict[str, Any]]:
        text_norm = (text or "").strip().lower()
        output: List[Dict[str, Any]] = []

        for record in self.list():
            for seg in record.get("segments", []):
                if speaker_id and seg.get("speaker_id") != speaker_id:
                    continue
                if emotion and seg.get("emotion") != emotion:
                    continue

                haystack = f"{seg.get('raw_text', '')} {seg.get('corrected_text', '')}".lower()
                if text_norm and text_norm not in haystack:
                    continue

                output.append(
                    {
                        "transcription_id": record["id"],
                        "segment_index": seg.get("index", 0),
                        "score": 1.0,
                        "start_sec": seg.get("start_sec", 0.0),
                        "end_sec": seg.get("end_sec", 0.0),
                        "raw_text": seg.get("raw_text", ""),
                        "corrected_text": seg.get("corrected_text", ""),
                        "speaker_id": seg.get("speaker_id", ""),
                        "emotion": seg.get("emotion", "neutral"),
                    }
                )

        return output
