from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

try:
    import librosa
except Exception:  # pragma: no cover - optional runtime dependency
    librosa = None

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover - optional runtime dependency
    torch = None
    nn = None


logger = logging.getLogger(__name__)


def _softmax_numpy(values: np.ndarray) -> np.ndarray:
    values = values - np.max(values)
    exp = np.exp(values)
    return exp / (np.sum(exp) + 1e-8)


if torch is not None:

    class AttentionPool(nn.Module):
        def __init__(self, input_dim: int = 128) -> None:
            super().__init__()
            self.attn1 = nn.Linear(input_dim, 32)
            self.attn2 = nn.Linear(32, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: [B, T, D]
            scores = self.attn2(torch.tanh(self.attn1(x)))
            weights = torch.softmax(scores, dim=1)
            pooled = torch.sum(weights * x, dim=1)
            return pooled


    class EmotionCNNLSTM(nn.Module):
        def __init__(self, input_dim: int = 80, num_classes: int = 8) -> None:
            super().__init__()
            self.cnn1 = nn.Sequential(
                nn.Conv1d(input_dim, 128, kernel_size=5, padding=2),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.MaxPool1d(2),
                nn.Dropout(0.15),
            )
            self.cnn2 = nn.Sequential(
                nn.Conv1d(128, 256, kernel_size=5, padding=2),
                nn.BatchNorm1d(256),
                nn.GELU(),
                nn.MaxPool1d(2),
                nn.Dropout(0.15),
            )
            self.cnn3 = nn.Sequential(
                nn.Conv1d(256, 128, kernel_size=3, padding=1),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.MaxPool1d(2),
                nn.Dropout(0.15),
            )
            self.lstm = nn.LSTM(
                input_size=128,
                hidden_size=64,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=0.3,
            )
            self.attn = AttentionPool(input_dim=128)
            self.classifier = nn.Sequential(
                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(64, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: [B, 80, T]
            x = self.cnn1(x)
            x = self.cnn2(x)
            x = self.cnn3(x)
            x = x.transpose(1, 2)  # [B, T, 128]
            x, _ = self.lstm(x)
            x = self.attn(x)
            return self.classifier(x)


class EmotionService:
    default_emotions = [
        "neutral",
        "calm",
        "happy",
        "sad",
        "angry",
        "fearful",
        "disgust",
        "surprised",
    ]

    def __init__(self, model_path: Path, sample_rate: int = 22050, duration_sec: float = 3.0) -> None:
        self.model_path = model_path
        self.sample_rate = sample_rate
        self.duration_sec = duration_sec

        self.model = None
        self.input_dim = 80
        self.num_classes = 8
        self.emotions = self.default_emotions

        self.feat_mean = np.zeros((80, 1), dtype=np.float32)
        self.feat_std = np.ones((80, 1), dtype=np.float32)

        self._load_model()

    def _safe_torch_load(self, path: Path, *, weights_only: bool) -> Any:
        if torch is None:
            raise RuntimeError("PyTorch is not installed")

        try:
            return torch.load(str(path), map_location="cpu", weights_only=weights_only)
        except TypeError:
            return torch.load(str(path), map_location="cpu")

    def _load_model(self) -> None:
        if torch is None or nn is None:
            logger.warning("PyTorch not available; emotion module will run in fallback mode")
            return

        if not self.model_path.exists():
            logger.warning("Emotion model not found at %s", self.model_path)
            return

        try:
            checkpoint = self._safe_torch_load(self.model_path, weights_only=False)

            if isinstance(checkpoint, dict):
                self.input_dim = int(checkpoint.get("input_dim", 80))
                self.num_classes = int(checkpoint.get("num_classes", 8))
                self.emotions = checkpoint.get("emotions", self.default_emotions)

                feat_mean = checkpoint.get("feat_mean")
                feat_std = checkpoint.get("feat_std")
                if feat_mean is not None and feat_std is not None:
                    mean = self._coerce_stat_array(feat_mean)
                    std = self._coerce_stat_array(feat_std)
                    self.feat_mean = mean
                    self.feat_std = np.where(np.abs(std) < 1e-6, 1.0, std)

                model = EmotionCNNLSTM(input_dim=self.input_dim, num_classes=self.num_classes)
                state_dict = checkpoint.get("model_state_dict", checkpoint)
                state_dict = self._remap_state_dict_keys(state_dict)
                missing, unexpected = model.load_state_dict(state_dict, strict=False)
                if missing:
                    logger.warning("Emotion model missing keys (%s): %s", len(missing), missing)
                if unexpected:
                    logger.warning("Emotion model unexpected keys (%s): %s", len(unexpected), unexpected)
                model.eval()
                self.model = model
            else:
                self.model = checkpoint

            logger.info("Emotion model loaded from %s", self.model_path)
        except Exception as exc:
            logger.exception("Failed to load emotion model: %s", exc)
            self.model = None

    def predict(self, audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        if audio.size == 0:
            return self._empty_prediction()

        if sample_rate != self.sample_rate:
            if librosa is None:
                return self._empty_prediction()
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=self.sample_rate)

        features = self._extract_features(audio)
        if features is None:
            return self._fallback_prediction(audio)

        if self.model is None or torch is None:
            return self._fallback_prediction(audio)

        try:
            with torch.no_grad():
                tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy()
        except Exception as exc:
            logger.warning("Emotion forward pass failed, using fallback: %s", exc)
            return self._fallback_prediction(audio)

        probs = np.asarray(probs, dtype=np.float32).reshape(-1)
        if probs.size == 0:
            return self._fallback_prediction(audio)

        emotions = self._resolve_emotion_labels(int(probs.size))

        scores = {emo: float(probs[i]) for i, emo in enumerate(emotions)}
        best_idx = int(np.argmax(probs))

        return {
            "label": emotions[best_idx],
            "confidence": float(probs[best_idx]),
            "scores": scores,
        }

    def _extract_features(self, audio: np.ndarray) -> np.ndarray | None:
        if librosa is None:
            return None

        target_samples = int(self.duration_sec * self.sample_rate)
        if len(audio) < target_samples:
            audio = np.pad(audio, (0, target_samples - len(audio)))
        elif len(audio) > target_samples:
            start = (len(audio) - target_samples) // 2
            audio = audio[start : start + target_samples]

        try:
            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=self.sample_rate,
                n_mfcc=40,
                n_fft=1024,
                hop_length=256,
            )
            delta = librosa.feature.delta(mfcc)
            features = np.concatenate([mfcc, delta], axis=0).astype(np.float32)
        except Exception as exc:
            logger.warning("Emotion feature extraction failed: %s", exc)
            return None

        mean, std = self._normalize_stats_for_features(features)

        normalized = (features - mean) / (std + 1e-8)
        return normalized

    def _coerce_stat_array(self, value: Any) -> np.ndarray:
        array = np.array(value, dtype=np.float32)
        if array.ndim == 0:
            return np.array([[float(array)]], dtype=np.float32)
        if array.ndim == 1:
            return array[:, None]
        if array.ndim > 2:
            array = array.reshape(array.shape[0], -1)
        return array.astype(np.float32)

    def _normalize_stats_for_features(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        feat_rows, feat_cols = features.shape

        mean = np.array(self.feat_mean, dtype=np.float32)
        std = np.array(self.feat_std, dtype=np.float32)

        if mean.ndim == 0 or std.ndim == 0:
            mean = np.zeros((feat_rows, 1), dtype=np.float32)
            std = np.ones((feat_rows, 1), dtype=np.float32)
            return mean, std

        if mean.ndim == 1:
            mean = mean[:, None]
        if std.ndim == 1:
            std = std[:, None]

        if mean.ndim > 2:
            mean = mean.reshape(mean.shape[0], -1)
        if std.ndim > 2:
            std = std.reshape(std.shape[0], -1)

        if mean.shape[0] != feat_rows or std.shape[0] != feat_rows:
            mean = np.zeros((feat_rows, 1), dtype=np.float32)
            std = np.ones((feat_rows, 1), dtype=np.float32)
            return mean, std

        if mean.shape[1] not in (1, feat_cols):
            mean = np.zeros((feat_rows, 1), dtype=np.float32)
        if std.shape[1] not in (1, feat_cols):
            std = np.ones((feat_rows, 1), dtype=np.float32)

        return mean, np.where(np.abs(std) < 1e-6, 1.0, std)

    def _resolve_emotion_labels(self, num_classes: int) -> List[str]:
        labels = list(self.emotions) if self.emotions else list(self.default_emotions)
        if num_classes <= 0:
            return []
        if len(labels) >= num_classes:
            return labels[:num_classes]
        labels.extend([f"class_{i}" for i in range(len(labels), num_classes)])
        return labels

    def _remap_state_dict_keys(self, state_dict: Any) -> Dict[str, Any]:
        if not isinstance(state_dict, dict):
            raise RuntimeError("Emotion checkpoint does not contain a valid state_dict")

        remapped: Dict[str, Any] = {}
        for key, value in state_dict.items():
            mapped = str(key)
            if mapped.startswith("module."):
                mapped = mapped[len("module.") :]

            # Map alternative checkpoint naming used by sequential blocks.
            mapped = mapped.replace("cnn.0.", "cnn1.0.")
            mapped = mapped.replace("cnn.1.", "cnn1.1.")
            mapped = mapped.replace("cnn.5.", "cnn2.0.")
            mapped = mapped.replace("cnn.6.", "cnn2.1.")
            mapped = mapped.replace("cnn.10.", "cnn3.0.")
            mapped = mapped.replace("cnn.11.", "cnn3.1.")
            mapped = mapped.replace("attention.0.", "attn.attn1.")
            mapped = mapped.replace("attention.2.", "attn.attn2.")

            remapped[mapped] = value

        return remapped

    def _fallback_prediction(self, audio: np.ndarray) -> Dict[str, Any]:
        # Heuristic fallback when model/runtime is unavailable.
        energy = float(np.mean(audio**2))
        zcr = float(np.mean(np.diff(np.sign(audio)) != 0))
        centroid = float(np.mean(np.abs(np.fft.rfft(audio))))

        logits = np.array(
            [
                1.2 - energy,
                1.0 - zcr,
                energy + 0.2,
                0.8 - centroid,
                zcr + 0.3,
                zcr + 0.1,
                centroid * 0.3,
                energy * 0.7 + zcr,
            ],
            dtype=np.float32,
        )
        probs = _softmax_numpy(logits)

        scores = {emo: float(probs[i]) for i, emo in enumerate(self.default_emotions)}
        idx = int(np.argmax(probs))
        return {
            "label": self.default_emotions[idx],
            "confidence": float(probs[idx]),
            "scores": scores,
        }

    def _empty_prediction(self) -> Dict[str, Any]:
        scores = {emo: 0.0 for emo in self.default_emotions}
        return {
            "label": "neutral",
            "confidence": 0.0,
            "scores": scores,
        }
