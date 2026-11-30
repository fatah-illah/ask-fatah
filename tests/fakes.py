"""Deterministic test doubles. No network."""

import hashlib
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from app.embeddings import Matrix, Vector, normalize
from app.llm import ChatMessage, JSONDict, LLMResult, ToolCallRecord, ToolExecutor
from app.retriever import Chunk, SearchHit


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


# --- chat doubles -------------------------------------------------------------


class FakeChatModel:
    """Scripted ChatModel: optionally runs tool calls through the real executor, then answers."""

    model = "fake-chat"

    def __init__(
        self,
        answer: str = "Fatahillah knows PostgreSQL.",
        tool_calls: list[tuple[str, JSONDict]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.answer = answer
        self.planned_tool_calls = tool_calls or []
        self.error = error
        self.calls: list[dict[str, Any]] = []
        self.tool_results: list[JSONDict] = []

    def generate(
        self,
        *,
        system: str,
        history: Sequence[ChatMessage],
        message: str,
        tool_declarations: Sequence[JSONDict],
        execute_tool: ToolExecutor,
    ) -> LLMResult:
        self.calls.append({"system": system, "history": list(history), "message": message})
        if self.error is not None:
            raise self.error
        records = []
        for name, args in self.planned_tool_calls:
            self.tool_results.append(execute_tool(name, args))
            records.append(ToolCallRecord(name, args))
        return LLMResult(self.answer, records, input_tokens=100, output_tokens=20)


class StubSearcher:
    """Returns fixed hits with chosen scores; records queries."""

    def __init__(self, scores: dict[str, float] | None = None) -> None:
        self.scores = scores or {"skills:databases": 0.75, "about:focus": 0.61, "contact": 0.40}
        self.queries: list[str] = []

    def search(self, query: str, k: int = 4) -> list[SearchHit]:
        self.queries.append(query)
        hits = [
            SearchHit(Chunk(cid, f"Label {cid}", f"Text of {cid}"), score)
            for cid, score in sorted(self.scores.items(), key=lambda kv: -kv[1])
        ]
        return hits[:k]
