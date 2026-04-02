from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np

try:
    import librosa
except Exception:  # pragma: no cover - optional runtime dependency
    librosa = None

try:
    from scipy.signal import resample_poly
except Exception:  # pragma: no cover - optional runtime dependency
    resample_poly = None


@dataclass
class AudioSegment:
    index: int
    start_sec: float
    end_sec: float
    audio: np.ndarray


class AudioPreprocessor:
    def __init__(self) -> None:
        self._noise_reducer = None
        try:
            import noisereduce as nr

            self._noise_reducer = nr
        except Exception:
            self._noise_reducer = None

    def load_audio(self, file_path: Path, sample_rate: int) -> np.ndarray:
        if librosa is not None:
            audio, _ = librosa.load(str(file_path), sr=sample_rate, mono=True)
            return audio.astype(np.float32)

        if file_path.suffix.lower() != ".wav":
            raise RuntimeError("librosa is required for non-wav audio decoding (mp3/webm/m4a/ogg).")

        import wave

        with wave.open(str(file_path), "rb") as wav:
            sr = wav.getframerate()
            channels = wav.getnchannels()
            frames = wav.readframes(wav.getnframes())

        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1)

        if sr != sample_rate:
            audio = self._resample(audio, sr, sample_rate)

        return audio.astype(np.float32)

    def normalize_amplitude(self, audio: np.ndarray) -> np.ndarray:
        peak = np.max(np.abs(audio)) + 1e-8
        return (audio / peak).astype(np.float32)

    def remove_noise(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        if self._noise_reducer is None:
            return audio

        try:
            denoised = self._noise_reducer.reduce_noise(y=audio, sr=sample_rate)
            return denoised.astype(np.float32)
        except Exception:
            return audio

    def trim_silence(self, audio: np.ndarray) -> np.ndarray:
        if librosa is None:
            return audio

        trimmed, _ = librosa.effects.trim(audio, top_db=30)
        return trimmed.astype(np.float32) if len(trimmed) else audio

    def preprocess(self, file_path: Path, sample_rate: int) -> np.ndarray:
        audio = self.load_audio(file_path, sample_rate)
        audio = self.normalize_amplitude(audio)
        audio = self.remove_noise(audio, sample_rate)
        audio = self.trim_silence(audio)
        return audio

    def segment_audio(
        self,
        audio: np.ndarray,
        sample_rate: int,
        max_segment_seconds: int,
        overlap_seconds: int,
    ) -> List[AudioSegment]:
        segment_size = max(1, int(max_segment_seconds * sample_rate))
        overlap = max(0, int(overlap_seconds * sample_rate))
        step = max(1, segment_size - overlap)

        if len(audio) <= segment_size:
            return [
                AudioSegment(
                    index=0,
                    start_sec=0.0,
                    end_sec=round(len(audio) / sample_rate, 3),
                    audio=audio,
                )
            ]

        segments: List[AudioSegment] = []
        idx = 0
        start = 0
        while start < len(audio):
            end = min(len(audio), start + segment_size)
            chunk = audio[start:end]
            if len(chunk) < int(0.6 * segment_size) and segments:
                break

            segments.append(
                AudioSegment(
                    index=idx,
                    start_sec=round(start / sample_rate, 3),
                    end_sec=round(end / sample_rate, 3),
                    audio=chunk,
                )
            )
            idx += 1
            if end >= len(audio):
                break
            start += step

        return segments

    def _resample(self, audio: np.ndarray, src_sr: int, target_sr: int) -> np.ndarray:
        if src_sr == target_sr:
            return audio

        if librosa is not None:
            return librosa.resample(audio, orig_sr=src_sr, target_sr=target_sr)

        if resample_poly is None:
            raise RuntimeError("No resampling backend available. Install librosa or scipy.")

        gcd = np.gcd(src_sr, target_sr)
        up = target_sr // gcd
        down = src_sr // gcd
        return resample_poly(audio, up, down).astype(np.float32)
