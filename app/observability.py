"""Structured JSON logging that never records raw client IPs or message text.

- One `request` event per HTTP request: request id, method, path, status, latency,
  a keyed hash of the client IP, and the number of X-Forwarded-For entries.
- /chat adds outcome, top retrieval score, tool names, and token counts.
- uvicorn's access log is disabled (it prints raw IPs); `python -m app` also turns off
  uvicorn's proxy-header rewriting so app.ratelimit.client_ip is the only IP logic.
"""

import hashlib
import hmac
import json
import logging
import secrets
import sys
from datetime import UTC, datetime
from typing import Any

LOGGER_NAME = "ask_fatah"
# Library loggers capped at WARNING. google-genai talks HTTP through httpx2 (Pydantic's fork,
# logger "httpx2") or httpx, whichever is importable: on Vercel only runtime deps exist, so
# it uses httpx2 and logs "HTTP Request: POST https://generativelanguage..." at INFO unless
# capped. Child loggers (httpcore2.http11, google_genai.models, ...) inherit the cap.
NOISY_LOGGERS = (
    "httpx",
    "httpx2",
    "httpcore",
    "httpcore2",
    "google_genai",
    "urllib3",
    "requests",
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "event": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        return json.dumps(payload, ensure_ascii=False, default=str)


class _StdoutHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """Writes to whatever sys.stdout is at emit time (works with test capture)."""

    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stdout
        super().emit(record)


def configure_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if not any(isinstance(h, _StdoutHandler) for h in logger.handlers):
        handler = _StdoutHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    # uvicorn's access log prints raw client IPs and full paths: switch it off even when
    # the app is started with plain `uvicorn app.main:app`.
    logging.getLogger("uvicorn.access").disabled = True
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    return logger


def log_event(event: str, level: int = logging.INFO, **fields: Any) -> None:
    logging.getLogger(LOGGER_NAME).log(level, event, extra={"fields": fields})


class IpHasher:
    """Keyed hash (HMAC-SHA256) so IPs can be correlated in logs but not reversed.

    A plain SHA-256 of an IPv4 address can be brute-forced in seconds; the key prevents
    that. Without LOG_IP_SALT a random per-process key is used (hashes then only match
    within one process lifetime).
    """

    def __init__(self, key: str | None) -> None:
        self._key = (key or secrets.token_hex(32)).encode()

    def __call__(self, ip: str) -> str:
        return hmac.new(self._key, ip.encode(), hashlib.sha256).hexdigest()[:16]
