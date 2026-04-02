from __future__ import annotations

import hashlib
from typing import Iterable, List

import numpy as np


class TextEmbeddingService:
    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.model = None

        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
            self.dimension = int(self.model.get_sentence_embedding_dimension())
        except Exception:
            self.model = None

    def embed_text(self, text: str) -> List[float]:
        text = text or ""
        if self.model is not None:
            vec = self.model.encode(text, normalize_embeddings=True)
            return np.asarray(vec, dtype=np.float32).tolist()

        return self._fallback_embedding(text).tolist()

    def embed_texts(self, texts: Iterable[str]) -> List[List[float]]:
        texts = list(texts)
        if self.model is not None:
            vectors = self.model.encode(texts, normalize_embeddings=True)
            return np.asarray(vectors, dtype=np.float32).tolist()

        return [self._fallback_embedding(text).tolist() for text in texts]

    def _fallback_embedding(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = text.lower().split()

        if not tokens:
            return vec

        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            for i, byte in enumerate(digest):
                idx = (i * 17 + byte) % self.dimension
                vec[idx] += (byte / 255.0) * 2.0 - 1.0

        norm = np.linalg.norm(vec) + 1e-8
        return vec / norm
