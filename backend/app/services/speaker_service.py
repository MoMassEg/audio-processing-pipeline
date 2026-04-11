from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple
from uuid import uuid4

import numpy as np

try:
    import librosa
except Exception:  # pragma: no cover - optional runtime dependency
    librosa = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # pragma: no cover - optional runtime dependency
    torch = None
    nn = None
    F = None


logger = logging.getLogger(__name__)


def _safe_skew(values: np.ndarray) -> float:
    if values.size < 3:
        return 0.0
    mean = float(np.mean(values))
    std = float(np.std(values)) + 1e-8
    normalized = (values - mean) / std
    return float(np.mean(normalized**3))


def _safe_kurtosis(values: np.ndarray) -> float:
    if values.size < 4:
        return 0.0
    mean = float(np.mean(values))
    std = float(np.std(values)) + 1e-8
    normalized = (values - mean) / std
    return float(np.mean(normalized**4) - 3.0)


@dataclass
class SpeakerMatch:
    speaker_id: str
    similarity: float


class AudioFeatureExtractor:
    """Extracts 40 acoustic features used by the speaker model."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate

    def extract_features(self, audio: np.ndarray) -> np.ndarray:
        audio = audio.astype(np.float32)
        if audio.size == 0:
            return np.zeros(40, dtype=np.float32)

        if librosa is None:
            return self._fallback_features(audio)

        hop = 160
        frame = 400

        rms = librosa.feature.rms(y=audio, frame_length=frame, hop_length=hop).flatten()
        zcr = librosa.feature.zero_crossing_rate(y=audio, frame_length=frame, hop_length=hop).flatten()

        pitch = self._extract_pitch(audio)
        centroid = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate).flatten()
        bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=self.sample_rate).flatten()
        rolloff_85 = librosa.feature.spectral_rolloff(y=audio, sr=self.sample_rate, roll_percent=0.85).flatten()
        rolloff_95 = librosa.feature.spectral_rolloff(y=audio, sr=self.sample_rate, roll_percent=0.95).flatten()
        flatness = librosa.feature.spectral_flatness(y=audio).flatten()

        stft = np.abs(librosa.stft(y=audio, n_fft=512, hop_length=hop)) ** 2
        freqs = librosa.fft_frequencies(sr=self.sample_rate, n_fft=512)
        band_edges = [(0, 500), (500, 1000), (1000, 3000), (3000, 8000)]
        band_energies = []
        for low, high in band_edges:
            band_mask = (freqs >= low) & (freqs < high)
            if not np.any(band_mask):
                band_energies.append(0.0)
                continue
            band_energies.append(float(np.mean(stft[band_mask])))

        jitter, shimmer, hnr, roughness = self._voice_quality(audio, pitch)

        duration_sec = len(audio) / self.sample_rate
        voiced_frames = np.count_nonzero(pitch > 0)
        voiced_ratio = voiced_frames / max(1, len(pitch))

        onset_env = librosa.onset.onset_strength(y=audio, sr=self.sample_rate)
        onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=self.sample_rate)
        speech_rate = float(len(onsets) / max(duration_sec, 1e-4))

        pause_ratio = float(np.mean(rms < (0.1 * (np.median(rms) + 1e-6))))
        energy_dynamics = float(np.std(np.diff(rms))) if rms.size > 1 else 0.0
        voiced_duration = float(duration_sec * voiced_ratio)

        mfcc = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=13)

        pitch_valid = pitch[pitch > 0]
        if pitch_valid.size == 0:
            pitch_valid = np.zeros(1, dtype=np.float32)

        features = [
            # Energy (6)
            float(np.mean(rms)),
            float(np.std(rms)),
            float(np.max(rms) - np.min(rms)),
            float(np.median(rms)),
            float(np.percentile(rms, 25)),
            float(np.percentile(rms, 75)),
            # ZCR (3)
            float(np.mean(zcr)),
            float(np.std(zcr)),
            float(np.median(zcr)),
            # Pitch (8)
            float(np.mean(pitch_valid)),
            float(np.std(pitch_valid)),
            float(np.max(pitch_valid) - np.min(pitch_valid)),
            float(np.median(pitch_valid)),
            float(np.percentile(pitch_valid, 10)),
            float(np.percentile(pitch_valid, 90)),
            _safe_skew(pitch_valid),
            _safe_kurtosis(pitch_valid),
            # Spectral (10)
            float(np.mean(centroid)),
            float(np.mean(bandwidth)),
            float(np.mean(rolloff_85)),
            float(np.mean(rolloff_95)),
            float(np.mean(flatness)),
            float(np.std(centroid)),
            band_energies[0],
            band_energies[1],
            band_energies[2],
            band_energies[3],
            # Voice quality (4)
            jitter,
            shimmer,
            hnr,
            roughness,
            # Temporal / Rhythm (5)
            speech_rate,
            pause_ratio,
            energy_dynamics,
            float(duration_sec),
            voiced_duration,
            # MFCC approximation (4)
            float(np.mean(mfcc)),
            float(np.std(mfcc)),
            float(np.mean(mfcc[0])),
            float(np.mean(mfcc[-1])),
        ]

        array = np.array(features, dtype=np.float32)
        if array.shape[0] != 40:
            raise RuntimeError(f"Expected 40 speaker features, got {array.shape[0]}")
        return array

    def _extract_pitch(self, audio: np.ndarray) -> np.ndarray:
        try:
            f0, _, _ = librosa.pyin(
                audio,
                fmin=65,
                fmax=400,
                sr=self.sample_rate,
                frame_length=1024,
                hop_length=256,
            )
            f0 = np.nan_to_num(f0, nan=0.0)
            return f0.astype(np.float32)
        except Exception:
            try:
                f0 = librosa.yin(audio, fmin=65, fmax=400, sr=self.sample_rate)
                f0 = np.nan_to_num(f0, nan=0.0)
                return f0.astype(np.float32)
            except Exception:
                return np.zeros(1, dtype=np.float32)

    def _voice_quality(self, audio: np.ndarray, pitch: np.ndarray) -> Tuple[float, float, float, float]:
        pitch_valid = pitch[pitch > 0]
        if pitch_valid.size < 3:
            jitter = 0.0
            roughness = 0.0
        else:
            periods = 1.0 / (pitch_valid + 1e-8)
            jitter = float(np.mean(np.abs(np.diff(periods))) / (np.mean(periods) + 1e-8))
            roughness = float(np.mean(np.abs(np.diff(pitch_valid))) / (np.mean(pitch_valid) + 1e-8))

        frame = 400
        hop = 160
        if len(audio) < frame:
            shimmer = 0.0
        else:
            windows = np.lib.stride_tricks.sliding_window_view(audio, frame)[::hop]
            peaks = np.max(np.abs(windows), axis=1)
            if peaks.size < 3:
                shimmer = 0.0
            else:
                shimmer = float(np.mean(np.abs(np.diff(peaks))) / (np.mean(peaks) + 1e-8))

        try:
            harmonic, percussive = librosa.effects.hpss(audio)
            h_energy = float(np.mean(harmonic**2))
            p_energy = float(np.mean(percussive**2))
            hnr = float(10.0 * np.log10((h_energy + 1e-8) / (p_energy + 1e-8)))
        except Exception:
            hnr = 0.0

        return jitter, shimmer, hnr, roughness

    def _fallback_features(self, audio: np.ndarray) -> np.ndarray:
        energy = float(np.mean(audio**2))
        std = float(np.std(audio))
        zc = float(np.mean(np.diff(np.sign(audio)) != 0))
        duration = len(audio) / self.sample_rate
        base = np.array([
            energy,
            std,
            energy * 0.8,
            std * 0.8,
            zc,
            duration,
            float(np.max(audio)),
            float(np.min(audio)),
        ])
        tiled = np.tile(base, 5)[:40]
        return tiled.astype(np.float32)


if torch is not None:

    class SpeakerEncoder(nn.Module):
        def __init__(self, input_dim: int = 40, embedding_dim: int = 64) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.LayerNorm(128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 128),
                nn.LayerNorm(128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, embedding_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            embedding = self.net(x)
            return F.normalize(embedding, p=2, dim=-1)


    class Big5Predictor(nn.Module):
        def __init__(self, embedding_dim: int = 64, input_dim: int = 40) -> None:
            super().__init__()
            total_dim = embedding_dim + input_dim
            self.net = nn.Sequential(
                nn.Linear(total_dim, 64),
                nn.LayerNorm(64),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(64, 32),
                nn.LayerNorm(32),
                nn.ReLU(),
                nn.Linear(32, 5),
                nn.Sigmoid(),
            )

        def forward(self, embedding: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
            merged = torch.cat([embedding, features], dim=-1)
            return self.net(merged)


    class SpeakerBig5Model(nn.Module):
        def __init__(self, input_dim: int = 40, embedding_dim: int = 64) -> None:
            super().__init__()
            self.encoder = SpeakerEncoder(input_dim=input_dim, embedding_dim=embedding_dim)
            self.big5 = Big5Predictor(embedding_dim=embedding_dim, input_dim=input_dim)

        def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            embedding = self.encoder(features)
            big5 = self.big5(embedding, features)
            return embedding, big5


class SpeakerDatabase:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("{}", encoding="utf-8")

    def _load(self) -> Dict[str, Any]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save(self, data: Dict[str, Any]) -> None:
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_profiles(self) -> List[Dict[str, Any]]:
        data = self._load()
        return list(data.values())

    def get_profile(self, speaker_id: str) -> Dict[str, Any] | None:
        return self._load().get(speaker_id)

    def find_best_match(self, embedding: np.ndarray) -> SpeakerMatch | None:
        data = self._load()
        best: SpeakerMatch | None = None

        for speaker_id, profile in data.items():
            stored = np.array(profile.get("embedding", []), dtype=np.float32)
            if stored.size == 0:
                continue
            similarity = float(np.dot(embedding, stored) / (np.linalg.norm(embedding) * np.linalg.norm(stored) + 1e-8))
            if best is None or similarity > best.similarity:
                best = SpeakerMatch(speaker_id=speaker_id, similarity=similarity)

        return best

    def upsert_profile(self, speaker_id: str, embedding: np.ndarray, big5: Dict[str, float], metadata: Dict[str, str]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        data = self._load()
        existing = data.get(speaker_id)

        if existing:
            old_count = int(existing.get("sample_count", 1))
            new_count = old_count + 1
            old_big5 = existing.get("big5", {})
            averaged_big5 = {
                key: float((old_big5.get(key, 0.0) * old_count + big5.get(key, 0.0)) / new_count)
                for key in ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]
            }
            payload = {
                **existing,
                "speaker_id": speaker_id,
                "embedding": embedding.tolist(),
                "big5": averaged_big5,
                "sample_count": new_count,
                "updated_at": now,
                "metadata": {**existing.get("metadata", {}), **metadata},
            }
            data[speaker_id] = payload
        else:
            data[speaker_id] = {
                "speaker_id": speaker_id,
                "embedding": embedding.tolist(),
                "big5": big5,
                "sample_count": 1,
                "created_at": now,
                "updated_at": now,
                "metadata": metadata,
            }

        self._save(data)

    def delete_profile(self, speaker_id: str) -> None:
        data = self._load()
        if speaker_id not in data:
            raise KeyError(f"Speaker '{speaker_id}' not found")
        del data[speaker_id]
        self._save(data)

    def update_profile(self, speaker_id: str, metadata: Dict[str, str] | None = None, big5: Dict[str, float] | None = None, embedding: list | np.ndarray | None = None) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        data = self._load()
        existing = data.get(speaker_id)
        if existing is None:
            raise KeyError(f"Speaker '{speaker_id}' not found")

        if metadata:
            existing["metadata"] = {**existing.get("metadata", {}), **metadata}
        if big5:
            existing["big5"] = {key: float(big5.get(key, existing.get("big5", {}).get(key, 0.0))) for key in ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]}
        if embedding is not None:
            if isinstance(embedding, np.ndarray):
                existing["embedding"] = embedding.tolist()
            else:
                existing["embedding"] = list(embedding)

        existing["updated_at"] = now
        data[speaker_id] = existing
        self._save(data)
        return existing


class SpeakerService:
    big5_keys = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]

    def __init__(
        self,
        model_path: Path,
        stats_path: Path,
        database_path: Path,
        threshold: float = 0.75,
    ) -> None:
        self.model_path = model_path
        self.stats_path = stats_path
        self.threshold = threshold
        self.extractor = AudioFeatureExtractor(sample_rate=16000)
        self.database = SpeakerDatabase(database_path)

        self.feature_mean = np.zeros(40, dtype=np.float32)
        self.feature_std = np.ones(40, dtype=np.float32)

        self.model = None
        self._load_stats()
        self._load_model()

    def _load_stats(self) -> None:
        if not self.stats_path.exists():
            logger.info("Speaker stats file not found (using default normalization): %s", self.stats_path)
            return

        try:
            stats = json.loads(self.stats_path.read_text(encoding="utf-8"))
            mean = np.array(stats.get("mean", np.zeros(40)), dtype=np.float32)
            std = np.array(stats.get("std", np.ones(40)), dtype=np.float32)
            if mean.shape[0] == 40 and std.shape[0] == 40:
                self.feature_mean = mean
                self.feature_std = np.where(np.abs(std) < 1e-6, 1.0, std)
                logger.info("Loaded speaker feature normalization stats")
        except Exception as exc:
            logger.warning("Failed to load speaker stats: %s", exc)

    def _safe_torch_load(self, path: Path, *, weights_only: bool) -> Any:
        if torch is None:
            raise RuntimeError("PyTorch is not installed")

        try:
            return torch.load(str(path), map_location="cpu", weights_only=weights_only)
        except TypeError:
            return torch.load(str(path), map_location="cpu")

    def _load_model(self) -> None:
        if torch is None or nn is None:
            logger.warning("PyTorch not available; speaker model will run in heuristic fallback mode")
            return

        if not self.model_path.exists():
            logger.warning("Speaker model not found at %s", self.model_path)
            return

        try:
            checkpoint = self._safe_torch_load(self.model_path, weights_only=True)
            model = SpeakerBig5Model(input_dim=40, embedding_dim=64)

            state_dict = self._extract_state_dict(checkpoint)
            state_dict = self._remap_state_dict_keys(state_dict)

            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if missing:
                logger.warning("Speaker model missing keys (%s): %s", len(missing), missing)
            if unexpected:
                logger.warning("Speaker model unexpected keys (%s): %s", len(unexpected), unexpected)

            model.eval()
            self.model = model
            logger.info("Speaker model loaded from %s", self.model_path)
        except Exception as exc:
            logger.exception("Failed to load speaker model: %s", exc)
            self.model = None

    def _extract_state_dict(self, checkpoint: Any) -> Dict[str, Any]:
        state_dict = None
        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            elif all(hasattr(v, "shape") for v in checkpoint.values()):
                state_dict = checkpoint

        if state_dict is None:
            state_dict = checkpoint

        if not isinstance(state_dict, dict):
            raise RuntimeError("Speaker checkpoint does not contain a valid state_dict")

        return state_dict

    def _remap_state_dict_keys(self, state_dict: Dict[str, Any]) -> Dict[str, Any]:
        remapped: Dict[str, Any] = {}

        for key, value in state_dict.items():
            mapped = str(key)
            if mapped.startswith("module."):
                mapped = mapped[len("module.") :]

            # Map checkpoint naming to current module naming.
            mapped = mapped.replace("speaker_encoder.encoder.", "encoder.net.")
            mapped = mapped.replace("speaker_encoder.net.", "encoder.net.")
            mapped = mapped.replace("big5_predictor.net.", "big5.net.")

            remapped[mapped] = value

        return remapped

    def identify(self, audio: np.ndarray, metadata: Dict[str, str] | None = None) -> Dict[str, Any]:
        metadata = metadata or {}

        raw_features = self.extractor.extract_features(audio)
        features = (raw_features - self.feature_mean) / (self.feature_std + 1e-8)

        if self.model is not None and torch is not None:
            with torch.no_grad():
                tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
                embedding_t, big5_t = self.model(tensor)
            embedding = embedding_t.squeeze(0).cpu().numpy().astype(np.float32)
            big5_values = big5_t.squeeze(0).cpu().numpy().astype(np.float32)
        else:
            embedding = self._fallback_embedding(features)
            big5_values = self._fallback_big5(features)

        match = self.database.find_best_match(embedding)
        is_new = True
        similarity = 0.0

        if match and match.similarity >= self.threshold:
            speaker_id = match.speaker_id
            similarity = match.similarity
            is_new = False
        else:
            speaker_id = f"SPK_{uuid4().hex[:8].upper()}"

        big5 = {key: float(np.clip(big5_values[idx], 0.0, 1.0)) for idx, key in enumerate(self.big5_keys)}
        self.database.upsert_profile(speaker_id, embedding, big5, metadata)

        return {
            "speaker_id": speaker_id,
            "similarity": float(similarity),
            "is_new": is_new,
            "embedding": embedding.tolist(),
            "big5": big5,
            "features": raw_features.tolist(),
        }

    def _fallback_embedding(self, features: np.ndarray) -> np.ndarray:
        projection = np.linspace(0.1, 1.1, 64 * 40, dtype=np.float32).reshape(64, 40)
        emb = projection @ features
        norm = np.linalg.norm(emb) + 1e-8
        return (emb / norm).astype(np.float32)

    def _fallback_big5(self, features: np.ndarray) -> np.ndarray:
        slices = [
            features[:8],
            features[8:16],
            features[16:24],
            features[24:32],
            features[32:40],
        ]
        values = np.array([np.mean(chunk) for chunk in slices], dtype=np.float32)
        values = 1.0 / (1.0 + np.exp(-values))
        return values.astype(np.float32)

    def list_speakers(self) -> List[Dict[str, Any]]:
        return self.database.list_profiles()

    def get_speaker(self, speaker_id: str) -> Dict[str, Any] | None:
        return self.database.get_profile(speaker_id)
