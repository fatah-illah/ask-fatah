"""Deterministic test doubles. No network."""

import hashlib
import re
from collections.abc import Sequence

import numpy as np

from app.embeddings import Matrix, Vector, normalize


class FakeEmbedder:
    """Bag-of-words hashing embedder: texts sharing words get similar vectors."""

    def __init__(self, model: str = "fake-embed", dimensions: int = 64) -> None:
        self.model = model
        self.dimensions = dimensions
        self.calls: list[tuple[str, int]] = []

    def _vector(self, text: str) -> Vector:
        vec = np.zeros(self.dimensions, dtype=np.float32)
        for word in re.findall(r"[a-z0-9#+.]+", text.lower()):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions
            vec[bucket] += 1.0
        return vec

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        self.calls.append(("documents", len(texts)))
        return normalize([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> Vector:
        self.calls.append(("query", 1))
        vector: Vector = normalize(self._vector(text))[0]
        return vector
