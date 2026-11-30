"""FastAPI application entry point. Run in production with `python -m app`."""

import logging
import secrets
import time
from collections.abc import Awaitable, Callable
from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.chat import ChatService
from app.config import Settings, get_settings
from app.denylist import compile_denylist
from app.embeddings import GeminiEmbedder
from app.knowledge import get_profile
from app.llm import GeminiChatModel, LLMError, LLMQuotaError
from app.observability import IpHasher, configure_logging, log_event
from app.ratelimit import RateLimiter, client_ip, forwarded_entry_count
from app.retriever import Retriever, load_default_index
from app.schemas import ChatRequest, ChatResponse

BUSY_DETAIL = "The assistant is busy right now. Please try again in a minute."
UNAVAILABLE_DETAIL = "The assistant is temporarily unavailable. Please try again later."
INTERNAL_DETAIL = "Something went wrong. Please try again later."
RATE_LIMITED_DETAIL = {
    "ip_minute": "Too many questions in a short time. Please wait a moment.",
    "ip_day": "You've reached today's question limit. Please come back tomorrow.",
    "global_day": "The assistant has reached its daily limit. Please come back tomorrow.",
}
# Only known routes are logged by name; anything else is "other" so URLs typed by
# visitors (which could contain text) never reach the logs. Query strings are never logged.
_LOGGED_PATHS = {"/health", "/chat", "/docs", "/openapi.json"}


@lru_cache
def get_chat_service() -> ChatService:
    """Built lazily on the first /chat call so /health stays fast on a cold start."""
    settings = get_settings()
    if settings.gemini_api_key is None:
        log_event("chat_unavailable", logging.ERROR, reason="GEMINI_API_KEY missing")
        raise HTTPException(status_code=503, detail=UNAVAILABLE_DETAIL)
    if settings.require_denylist and not settings.denylist:
        log_event("chat_unavailable", logging.ERROR, reason="DENYLIST required but empty")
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


def _log_fields(request: Request) -> dict[str, Any]:
    fields: dict[str, Any] | None = getattr(request.state, "log_fields", None)
    if fields is None:
        fields = request.state.log_fields = {}
    return fields


def enforce_rate_limit(request: Request) -> None:
    settings: Settings = request.app.state.settings
    limiter: RateLimiter = request.app.state.rate_limiter
    ip = client_ip(request, settings.client_ip_header, settings.trusted_proxy_hops)
    decision = limiter.check(ip)
    if not decision.allowed:
        _log_fields(request)["rate_limited"] = decision.scope
        raise HTTPException(
            status_code=429,
            detail=RATE_LIMITED_DETAIL[decision.scope],
            headers={"Retry-After": str(decision.retry_after)},
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    hash_ip = IpHasher(settings.log_ip_salt.get_secret_value() if settings.log_ip_salt else None)

    app = FastAPI(title="ask-fatah", version=__version__)
    app.state.settings = settings
    app.state.rate_limiter = RateLimiter(
        per_minute=settings.rate_limit_per_minute,
        per_day=settings.rate_limit_per_day,
        global_per_day=settings.global_daily_cap,
    )

    @app.middleware("http")
    async def log_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = secrets.token_hex(8)
        fields = _log_fields(request)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            # Never re-raise: the server would print a traceback, which could include
            # request data. Log only the exception type.
            fields["error_type"] = type(exc).__name__
            response = JSONResponse({"detail": INTERNAL_DETAIL}, status_code=500)
        path = request.url.path
        ip = client_ip(request, settings.client_ip_header, settings.trusted_proxy_hops)
        log_event(
            "request",
            logging.WARNING if response.status_code >= 500 else logging.INFO,
            request_id=request_id,
            method=request.method,
            path=path if path in _LOGGED_PATHS else "other",
            status=response.status_code,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
            ip_hash=hash_ip(ip),
            forwarded_entries=forwarded_entry_count(request, settings.client_ip_header),
            **fields,
        )
        response.headers["X-Request-ID"] = request_id
        return response

    # Added after the logging middleware so it wraps it: CORS headers are applied to
    # every response, including 500s produced by the logging middleware.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        expose_headers=["Retry-After", "X-Request-ID"],
        allow_credentials=False,
        max_age=600,
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        """Cheap liveness check used to wake the service; never calls Gemini or rate limits."""
        return {"status": "ok", "version": __version__}

    @app.post("/chat", response_model=ChatResponse, dependencies=[Depends(enforce_rate_limit)])
    def chat(
        body: ChatRequest,
        request: Request,
        service: Annotated[ChatService, Depends(get_chat_service)],
    ) -> ChatResponse:
        fields = _log_fields(request)
        fields["history_len"] = len(body.history)
        fields["message_chars"] = len(body.message)  # length only, never the text
        try:
            result = service.handle(body)
        except LLMQuotaError as exc:
            fields["llm_error"] = str(exc)
            raise HTTPException(503, BUSY_DETAIL, headers={"Retry-After": "60"}) from exc
        except LLMError as exc:
            fields["llm_error"] = str(exc)
            raise HTTPException(503, UNAVAILABLE_DETAIL) from exc
        fields.update(
            outcome=result.outcome,
            top_score=None if result.top_score is None else round(result.top_score, 3),
            tools=result.tool_names,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            sources=len(result.response.sources),
        )
        return result.response

    log_event(
        "app_created",
        version=__version__,
        chat_model=settings.gemini_model,
        embed_model=settings.gemini_embed_model,
        allowed_origins=settings.allowed_origins,
        trusted_proxy_hops=settings.trusted_proxy_hops,
        denylist_terms=len(settings.denylist),  # count only
        require_denylist=settings.require_denylist,
    )
    return app


app = create_app()
