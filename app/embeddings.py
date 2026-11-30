"""Text embeddings behind a small Protocol so tests never touch the network."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import numpy.typing as npt

Vector = npt.NDArray[np.float32]
Matrix = npt.NDArray[np.float32]

EMBED_DIMENSIONS = 768


class Embedder(Protocol):
    model: str
    dimensions: int

    def embed_documents(self, texts: Sequence[str]) -> Matrix: ...

    def embed_query(self, text: str) -> Vector: ...


def normalize(matrix: npt.ArrayLike) -> Matrix:
    """L2-normalise rows. gemini-embedding-001 only pre-normalises 3072-d vectors."""
    array = np.atleast_2d(np.asarray(matrix, dtype=np.float32))
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (array / norms).astype(np.float32)


class GeminiEmbedder:
    """gemini-embedding-001 via the google-genai SDK, with retrieval task types."""

    def __init__(self, api_key: str, model: str, dimensions: int = EMBED_DIMENSIONS) -> None:
        from google import genai  # local import keeps app start-up and tests light

        self._client = genai.Client(api_key=api_key)
        self.model = model
        self.dimensions = dimensions

    def _embed(self, texts: Sequence[str], task_type: str) -> Matrix:
        from google.genai import errors, types

        from app.llm import LLMError, LLMQuotaError

        try:
            response = self._client.models.embed_content(
                model=self.model,
                contents=list(texts),
                config=types.EmbedContentConfig(
                    task_type=task_type, output_dimensionality=self.dimensions
                ),
            )
        except errors.APIError as exc:
            if exc.code == 429:
                raise LLMQuotaError("Gemini embedding quota exceeded") from exc
            raise LLMError(f"Gemini embedding error {exc.code} (model {self.model})") from exc
        except Exception as exc:
            raise LLMError(f"Gemini embedding call failed: {type(exc).__name__}") from exc
        embeddings = response.embeddings or []
        if len(embeddings) != len(texts):
            raise LLMError(f"expected {len(texts)} embeddings, got {len(embeddings)}")
        return normalize([e.values or [] for e in embeddings])

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> Vector:
        vector: Vector = self._embed([text], "RETRIEVAL_QUERY")[0]
        return vector
