"""FastAPI application entry point."""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException

from app import __version__
from app.chat import ChatService
from app.config import get_settings
from app.denylist import compile_denylist
from app.embeddings import GeminiEmbedder
from app.knowledge import get_profile
from app.llm import GeminiChatModel, LLMError, LLMQuotaError
from app.retriever import Retriever, load_default_index
from app.schemas import ChatRequest, ChatResponse

BUSY_DETAIL = "The assistant is busy right now. Please try again in a minute."
UNAVAILABLE_DETAIL = "The assistant is temporarily unavailable. Please try again later."


@lru_cache
def get_chat_service() -> ChatService:
    """Built lazily on the first /chat call so /health stays fast on a cold start."""
    settings = get_settings()
    if settings.gemini_api_key is None:
        raise HTTPException(status_code=503, detail=UNAVAILABLE_DETAIL)
    key = settings.gemini_api_key.get_secret_value()
    return ChatService(
        profile=get_profile(),
        retriever=Retriever(load_default_index(), GeminiEmbedder(key, settings.gemini_embed_model)),
        model=GeminiChatModel(key, settings.gemini_model),
        denylist=compile_denylist(settings.denylist),
        relevance_threshold=settings.relevance_threshold,
        retrieval_k=settings.retrieval_k,
    )


def create_app() -> FastAPI:
    app = FastAPI(title="ask-fatah", version=__version__)

    @app.get("/health")
    def health() -> dict[str, str]:
        """Cheap liveness check used to wake the service; never calls Gemini."""
        return {"status": "ok", "version": __version__}

    @app.post("/chat", response_model=ChatResponse)
    def chat(
        request: ChatRequest,
        service: Annotated[ChatService, Depends(get_chat_service)],
    ) -> ChatResponse:
        try:
            return service.handle(request).response
        except LLMQuotaError as exc:
            raise HTTPException(503, BUSY_DETAIL, headers={"Retry-After": "60"}) from exc
        except LLMError as exc:
            raise HTTPException(503, UNAVAILABLE_DETAIL) from exc

    return app


app = create_app()
