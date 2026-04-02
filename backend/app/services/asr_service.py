from __future__ import annotations

import logging
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np

try:
    import soundfile as sf
except Exception:  # pragma: no cover - optional runtime dependency
    sf = None

try:
    import torch
except Exception:  # pragma: no cover - optional runtime dependency
    torch = None


logger = logging.getLogger(__name__)


class ASRService:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.model: Any = None
        self._load_attempted = False

    def _load_model(self) -> None:
        if self._load_attempted:
            return

        self._load_attempted = True

        if torch is None:
            logger.warning("PyTorch not installed. ASR module will run in fallback mode.")
            return

        if not self.model_path.exists():
            logger.warning("ASR model not found at %s", self.model_path)
            return

        try:
            self.model = torch.jit.load(str(self.model_path), map_location="cpu")
            if hasattr(self.model, "eval"):
                self.model.eval()
            logger.info("Loaded ASR model as TorchScript from %s", self.model_path)
            return
        except Exception:
            pass

        try:
            obj = torch.load(str(self.model_path), map_location="cpu")
            if hasattr(obj, "eval"):
                obj.eval()
            self.model = obj
            logger.info("Loaded ASR model checkpoint from %s", self.model_path)
        except Exception as exc:
            logger.exception("Failed to load ASR model: %s", exc)
            self.model = None

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        self._load_model()

        if audio.size == 0:
            return ""

        if self.model is None:
            return ""

        normalized = audio.astype(np.float32)

        output = self._try_transcribe_method(normalized, sample_rate)
        if output:
            return output

        output = self._try_named_methods(normalized, sample_rate)
        if output:
            return output

        output = self._try_callable_with_path(normalized, sample_rate)
        if output:
            return output

        output = self._try_callable_inference(normalized, sample_rate)
        if output:
            return output

        return ""

    def transcribe_file(self, file_path: Path, sample_rate: int = 16000) -> str:
        self._load_model()
        if self.model is None:
            return ""
        if not file_path.exists():
            return ""

        output = self._try_transcribe_path_method(file_path)
        if output:
            return output

        # Last chance: load/convert and use waveform inference.
        try:
            import librosa

            audio, _ = librosa.load(str(file_path), sr=sample_rate, mono=True)
            return self.transcribe(audio.astype(np.float32), sample_rate=sample_rate)
        except Exception:
            return ""

    def _try_transcribe_method(self, audio: np.ndarray, sample_rate: int) -> str:
        if not hasattr(self.model, "transcribe"):
            return ""

        transcribe_fn = getattr(self.model, "transcribe")
        try:
            temp_file = self._write_temp_wav(audio, sample_rate)
            try:
                out = transcribe_fn(temp_file)
            finally:
                Path(temp_file).unlink(missing_ok=True)
            return self._parse_output(out)
        except Exception:
            pass

        try:
            out = transcribe_fn(audio, sample_rate)
            return self._parse_output(out)
        except Exception:
            return ""

    def _try_transcribe_path_method(self, file_path: Path) -> str:
        method_names = ("transcribe", "predict", "infer", "recognize", "decode")
        for name in method_names:
            fn = getattr(self.model, name, None)
            if fn is None:
                continue
            try:
                out = fn(str(file_path))
                parsed = self._parse_output(out)
                if parsed:
                    return parsed
            except Exception:
                continue
        return ""

    def _try_named_methods(self, audio: np.ndarray, sample_rate: int) -> str:
        method_names = ("predict", "infer", "inference", "recognize", "decode", "asr", "forward")
        tensor = torch.from_numpy(audio).float().unsqueeze(0) if torch is not None else None
        for name in method_names:
            fn = getattr(self.model, name, None)
            if fn is None:
                continue
            call_variants = [
                (audio, sample_rate),
                (audio,),
            ]
            if tensor is not None:
                call_variants.extend(
                    [
                        (tensor, sample_rate),
                        (tensor,),
                    ]
                )
            for args in call_variants:
                try:
                    with torch.no_grad() if torch is not None else _null_ctx():
                        out = fn(*args)
                    parsed = self._parse_output(out)
                    if parsed:
                        return parsed
                except Exception:
                    continue
        return ""

    def _try_callable_with_path(self, audio: np.ndarray, sample_rate: int) -> str:
        if not callable(self.model):
            return ""
        try:
            temp_file = self._write_temp_wav(audio, sample_rate)
            try:
                out = self.model(str(temp_file))
            finally:
                Path(temp_file).unlink(missing_ok=True)
            return self._parse_output(out)
        except Exception:
            return ""

    def _try_callable_inference(self, audio: np.ndarray, sample_rate: int) -> str:
        if torch is None or not callable(self.model):
            return ""

        tensor = torch.from_numpy(audio).float().unsqueeze(0)

        for args in (
            (tensor,),
            (tensor, sample_rate),
        ):
            try:
                with torch.no_grad():
                    out = self.model(*args)
                parsed = self._parse_output(out)
                if parsed:
                    return parsed
            except Exception:
                continue

        return ""

    def _parse_output(self, output: Any) -> str:
        if output is None:
            return ""

        if isinstance(output, str):
            return self._clean_text(output)

        if isinstance(output, dict):
            for key in ("text", "transcript", "prediction", "raw_text"):
                value = output.get(key)
                if isinstance(value, str) and value.strip():
                    return self._clean_text(value)
            # Some wrappers return nested payload.
            for key in ("result", "output", "data"):
                nested = output.get(key)
                parsed_nested = self._parse_output(nested)
                if parsed_nested:
                    return parsed_nested
            return ""

        if isinstance(output, (list, tuple)) and output:
            if isinstance(output[0], str):
                return self._clean_text(" ".join(output))
            return self._parse_output(output[0])

        if torch is not None and isinstance(output, torch.Tensor):
            if output.ndim == 0:
                return str(output.item())
            # Tensor output is often token IDs/logits and cannot be safely decoded here.
            return ""

        return ""

    def _write_temp_wav(self, audio: np.ndarray, sample_rate: int) -> str:
        fd, path = tempfile.mkstemp(suffix=".wav")
        Path(path).unlink(missing_ok=True)

        if sf is not None:
            sf.write(path, audio, sample_rate)
            return path

        pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(path, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(pcm.tobytes())
        return path

    @staticmethod
    def _clean_text(text: str) -> str:
        return " ".join(text.strip().split())


class _null_ctx:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False
