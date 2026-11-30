"""Chat orchestration: checks → retrieval → relevance gate → LLM + tools → output filter."""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from app.denylist import contains_denied
from app.guardrails import (
    GREETING_REPLY,
    OFF_TOPIC_REPLY,
    build_system_prompt,
    is_greeting,
    relevant_hits,
    unnamed_organization_reply,
)
from app.knowledge import Profile
from app.llm import ChatMessage, ChatModel
from app.retriever import SearchHit
from app.schemas import MAX_HISTORY_MESSAGES, ChatRequest, ChatResponse, Source
from app.tools import TOOL_DECLARATIONS, call_tool

Outcome = Literal["answered", "greeting", "off_topic", "confidential_input", "filtered_output"]


class Searcher(Protocol):
    def search(self, query: str, k: int = 4) -> list[SearchHit]: ...


@dataclass
class ChatResult:
    response: ChatResponse
    outcome: Outcome
    top_score: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    tool_names: list[str] = field(default_factory=list)


class ChatService:
    def __init__(
        self,
        *,
        profile: Profile,
        retriever: Searcher,
        model: ChatModel,
        denylist: re.Pattern[str] | None,
        relevance_threshold: float,
        retrieval_k: int = 4,
    ) -> None:
        self._profile = profile
        self._retriever = retriever
        self._model = model
        self._denylist = denylist
        self._threshold = relevance_threshold
        self._k = retrieval_k

    @staticmethod
    def _history(request: ChatRequest) -> list[ChatMessage]:
        recent = request.history[-MAX_HISTORY_MESSAGES:]
        return [ChatMessage(item.role, item.content) for item in recent]

    @staticmethod
    def _retrieval_query(message: str, history: Sequence[ChatMessage]) -> str:
        """Include the previous user question so follow-ups ("and before that?") still match."""
        previous = next((m.text for m in reversed(history) if m.role == "user"), None)
        return f"{previous}\n{message}" if previous else message

    def handle(self, request: ChatRequest) -> ChatResult:
        message = request.message

        if is_greeting(message):
            return ChatResult(ChatResponse(answer=GREETING_REPLY), "greeting")

        if contains_denied(message, self._denylist):
            reply = unnamed_organization_reply(self._profile)
            return ChatResult(ChatResponse(answer=reply), "confidential_input")

        history = self._history(request)
        hits = self._retriever.search(self._retrieval_query(message, history), k=self._k)
        top_score = hits[0].score if hits else None
        relevant = relevant_hits(hits, self._threshold)
        if not relevant:
            return ChatResult(
                ChatResponse(answer=OFF_TOPIC_REPLY, refused=True), "off_topic", top_score
            )

        llm = self._model.generate(
            system=build_system_prompt(self._profile, relevant),
            history=history,
            message=message,
            tool_declarations=TOOL_DECLARATIONS,
            execute_tool=call_tool,
        )
        tool_names = [call.name for call in llm.tool_calls]

        unnamed_reply = unnamed_organization_reply(self._profile)
        outcome: Outcome
        if contains_denied(llm.text, self._denylist):
            outcome = "filtered_output"
            response = ChatResponse(answer=unnamed_reply)
        elif llm.text.strip() == unnamed_reply:
            # Same shape as the confidential-input path, so responses can't be told apart.
            outcome = "answered"
            response = ChatResponse(answer=unnamed_reply)
        else:
            outcome = "answered"
            response = ChatResponse(
                answer=llm.text,
                sources=[Source(id=h.chunk.id, label=h.chunk.source) for h in relevant],
                tool_calls=tool_names,
                refused=llm.text.strip() == OFF_TOPIC_REPLY,
            )
        return ChatResult(
            response,
            outcome,
            top_score=top_score,
            input_tokens=llm.input_tokens,
            output_tokens=llm.output_tokens,
            tool_names=tool_names,
        )
