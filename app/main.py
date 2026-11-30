"""FastAPI application entry point."""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.chat import ChatService
from app.config import Settings, get_settings
from app.denylist import compile_denylist
from app.embeddings import GeminiEmbedder
from app.knowledge import get_profile
from app.llm import GeminiChatModel, LLMError, LLMQuotaError
from app.ratelimit import RateLimiter, client_ip
from app.retriever import Retriever, load_default_index
from app.schemas import ChatRequest, ChatResponse

BUSY_DETAIL = "The assistant is busy right now. Please try again in a minute."
UNAVAILABLE_DETAIL = "The assistant is temporarily unavailable. Please try again later."
RATE_LIMITED_DETAIL = {
    "ip_minute": "Too many questions in a short time. Please wait a moment.",
    "ip_day": "You've reached today's question limit. Please come back tomorrow.",
    "global_day": "The assistant has reached its daily limit. Please come back tomorrow.",
}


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


def enforce_rate_limit(request: Request) -> None:
    settings: Settings = request.app.state.settings
    limiter: RateLimiter = request.app.state.rate_limiter
    ip = client_ip(request, settings.client_ip_header, settings.trusted_proxy_hops)
    decision = limiter.check(ip)
    if not decision.allowed:
        raise HTTPException(
            status_code=429,
            detail=RATE_LIMITED_DETAIL[decision.scope],
            headers={"Retry-After": str(decision.retry_after)},
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="ask-fatah", version=__version__)
    app.state.settings = settings
    app.state.rate_limiter = RateLimiter(
        per_minute=settings.rate_limit_per_minute,
        per_day=settings.rate_limit_per_day,
        global_per_day=settings.global_daily_cap,
    )
    # Browsers only: CORS does not stop curl or scripts. Rate limits protect the quota.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        expose_headers=["Retry-After"],
        allow_credentials=False,
        max_age=600,
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        """Cheap liveness check used to wake the service; never calls Gemini or rate limits."""
        return {"status": "ok", "version": __version__}

    @app.post("/chat", response_model=ChatResponse, dependencies=[Depends(enforce_rate_limit)])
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
