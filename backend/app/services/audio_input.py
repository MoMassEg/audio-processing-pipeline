from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile


class AudioInputService:
    allowed_extensions = {".wav", ".mp3", ".webm", ".m4a", ".ogg"}

    def __init__(self, upload_dir: Path) -> None:
        self.upload_dir = upload_dir
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    async def save_upload(self, file: UploadFile, source_type: str) -> Path:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in self.allowed_extensions:
            raise ValueError(
                f"Unsupported audio format '{suffix}'. Allowed: {', '.join(sorted(self.allowed_extensions))}"
            )

        target = self.upload_dir / f"{source_type}_{uuid4().hex}{suffix}"
        with target.open("wb") as handle:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
        return target
