"""Logs must never contain raw client IPs or message text; they must contain useful metadata."""

import contextlib
import json
import logging
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.chat import ChatService
from app.config import Settings
from app.denylist import compile_denylist
from app.knowledge import load_profile
from app.main import create_app, get_chat_service
from app.observability import NOISY_LOGGERS, IpHasher
from tests.fakes import FakeChatModel, StubSearcher

ROOT = Path(__file__).resolve().parent.parent
CLIENT_IP = "198.51.100.23"  # TEST-NET-2 documentation address
SPOOFED_IP = "203.0.113.99"
SECRET_TEXT = "PINEAPPLE-WALRUS-7731"  # distinctive marker inside questions


def make_client(model: FakeChatModel | None = None, **settings: Any) -> TestClient:
    app = create_app(Settings(_env_file=None, LOG_IP_SALT="test-salt", **settings))
    service = ChatService(
        profile=load_profile(),
        retriever=StubSearcher(),
        model=model or FakeChatModel(tool_calls=[("get_contact", {})]),
        denylist=compile_denylist(["ZQX"]),
        relevance_threshold=0.58,
    )
    app.dependency_overrides[get_chat_service] = lambda: service
    return TestClient(app, raise_server_exceptions=False)


def events(output: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in output.splitlines() if line.startswith("{")]


def request_events(output: str) -> list[dict[str, Any]]:
    return [e for e in events(output) if e["event"] == "request"]


def assert_clean(output: str) -> None:
    assert CLIENT_IP not in output
    assert SPOOFED_IP not in output
    assert SECRET_TEXT not in output


def headers() -> dict[str, str]:
    return {"X-Forwarded-For": f"{SPOOFED_IP}, {CLIENT_IP}"}


def test_chat_request_is_logged_with_metadata_only(capsys: pytest.CaptureFixture[str]) -> None:
    with make_client() as c:
        response = c.post(
            "/chat", json={"message": f"Which databases? {SECRET_TEXT}"}, headers=headers()
        )
    assert response.status_code == 200
    out = capsys.readouterr()
    assert_clean(out.out + out.err)

    [event] = request_events(out.out)
    assert event["path"] == "/chat" and event["status"] == 200
    assert event["outcome"] == "answered"
    assert event["tools"] == ["get_contact"]
    assert (event["input_tokens"], event["output_tokens"]) == (100, 20)
    assert event["message_chars"] == len(f"Which databases? {SECRET_TEXT}")
    assert event["forwarded_entries"] == 2
    assert event["ip_hash"] == IpHasher("test-salt")(CLIENT_IP)
    assert event["request_id"] == response.headers["x-request-id"]
    assert isinstance(event["latency_ms"], float)


def test_refusals_greetings_and_validation_errors_are_clean(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with make_client() as c:
        c.post("/chat", json={"message": "hi"}, headers=headers())
        c.post("/chat", json={"message": SECRET_TEXT * 30}, headers=headers())  # 422, too long
        c.post("/chat", json={"message": f"ZQX {SECRET_TEXT}"}, headers=headers())
    out = capsys.readouterr()
    assert_clean(out.out + out.err)
    statuses_outcomes = [(e["status"], e.get("outcome")) for e in request_events(out.out)]
    assert statuses_outcomes == [(200, "greeting"), (422, None), (200, "confidential_input")]


def test_unknown_paths_and_query_strings_are_not_logged(capsys: pytest.CaptureFixture[str]) -> None:
    with make_client() as c:
        c.get(f"/{SECRET_TEXT}", headers=headers())
        c.get(f"/health?q={SECRET_TEXT}", headers=headers())
    out = capsys.readouterr()
    assert_clean(out.out + out.err)
    assert [e["path"] for e in request_events(out.out)] == ["other", "/health"]


def test_unexpected_error_returns_generic_500_and_logs_only_the_type(
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = FakeChatModel(error=RuntimeError(f"boom with {SECRET_TEXT} from {CLIENT_IP}"))
    with make_client(model) as c:
        response = c.post("/chat", json={"message": "Which databases?"}, headers=headers())
    assert response.status_code == 500
    assert response.json() == {"detail": "Something went wrong. Please try again later."}
    out = capsys.readouterr()
    assert_clean(out.out + out.err)
    assert "Traceback" not in out.out + out.err
    [event] = request_events(out.out)
    assert event["error_type"] == "RuntimeError" and event["level"] == "warning"


def test_rate_limited_requests_are_logged(capsys: pytest.CaptureFixture[str]) -> None:
    with make_client(RATE_LIMIT_PER_MINUTE=1) as c:
        c.post("/chat", json={"message": "Which databases?"}, headers=headers())
        c.post("/chat", json={"message": "Which databases?"}, headers=headers())
    out = capsys.readouterr()
    assert [e.get("rate_limited") for e in request_events(out.out)] == [None, "ip_minute"]


def test_startup_event_has_no_secrets(capsys: pytest.CaptureFixture[str]) -> None:
    create_app(Settings(_env_file=None, GEMINI_API_KEY="key-123", DENYLIST="Hidden Corp"))
    out = capsys.readouterr().out
    [event] = [e for e in events(out) if e["event"] == "app_created"]
    assert event["denylist_terms"] == 1
    assert "key-123" not in out and "Hidden Corp" not in out


def test_uvicorn_access_log_is_disabled() -> None:
    create_app(Settings(_env_file=None))
    assert logging.getLogger("uvicorn.access").disabled


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def vercel_root_logging() -> Iterator[_Capture]:
    """Reproduce Vercel's bootstrap: basicConfig(level=INFO, force=True) BEFORE our import."""
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    saved_levels = {name: logging.getLogger(name).level for name in NOISY_LOGGERS}
    for name in NOISY_LOGGERS:  # start from a clean slate, as in a fresh process
        logging.getLogger(name).setLevel(logging.NOTSET)
    capture = _Capture()
    logging.basicConfig(level=logging.INFO, handlers=[capture], force=True)
    try:
        yield capture
    finally:
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)
        for name, level in saved_levels.items():
            logging.getLogger(name).setLevel(level)


def test_http_client_info_logs_are_dropped_under_vercel_logging(
    vercel_root_logging: _Capture,
) -> None:
    create_app(Settings(_env_file=None))
    for name in (*NOISY_LOGGERS, "httpcore2.http11", "google_genai.models"):
        logging.getLogger(name).info("HTTP Request: POST https://example.invalid/?key=secret")
    logging.getLogger("httpx2").warning("real problem")
    messages = [r.getMessage() for r in vercel_root_logging.records]
    assert messages == ["real problem"]


def test_real_httpx2_request_is_not_logged(vercel_root_logging: _Capture) -> None:
    import http.server
    import threading

    import httpx2

    create_app(Settings(_env_file=None))
    server = http.server.HTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler)
    threading.Thread(target=server.handle_request, daemon=True).start()
    with contextlib.suppress(httpx2.HTTPError):
        httpx2.get(f"http://127.0.0.1:{server.server_port}/x", timeout=5)
    server.server_close()
    assert not [r for r in vercel_root_logging.records if r.name.startswith(("httpx", "httpcore"))]


@pytest.mark.parametrize("library", ["httpx", "httpx2"])
def test_every_http_client_google_genai_can_use_is_capped(library: str) -> None:
    """Guard: if a client library logs under a name we don't cap, this fails."""
    client_module = pytest.importorskip(f"{library}._client")
    logger_name: str = client_module.logger.name
    assert logger_name.split(".")[0] in NOISY_LOGGERS


class TestIpHasher:
    def test_stable_for_same_key(self) -> None:
        assert IpHasher("k")("1.2.3.4") == IpHasher("k")("1.2.3.4")

    def test_differs_across_keys_and_ips(self) -> None:
        assert IpHasher("k1")("1.2.3.4") != IpHasher("k2")("1.2.3.4")
        assert IpHasher("k")("1.2.3.4") != IpHasher("k")("1.2.3.5")

    def test_random_key_when_unset(self) -> None:
        assert IpHasher(None)("1.2.3.4") != IpHasher(None)("1.2.3.4")

    def test_output_does_not_contain_ip(self) -> None:
        digest = IpHasher("k")("1.2.3.4")
        assert len(digest) == 16 and "1.2.3.4" not in digest


# --- real server: everything uvicorn prints, not just our logger -------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _send(url: str, data: bytes | None = None) -> None:
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "X-Forwarded-For": f"{SPOOFED_IP}, {CLIENT_IP}",
        },
    )
    with contextlib.suppress(urllib.error.HTTPError):
        urllib.request.urlopen(req, timeout=10).read()


@pytest.mark.parametrize(
    "command",
    [
        [sys.executable, "-m", "app"],  # production entry point
        [sys.executable, "-m", "uvicorn", "app.main:app", "--port", "{port}"],  # plain uvicorn
    ],
    ids=["python-m-app", "plain-uvicorn"],
)
def test_real_server_output_contains_no_ip_or_text(command: list[str], tmp_path: Path) -> None:
    port = _free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GEMINI_", "DENYLIST", "LOG_"))}
    env.update(PORT=str(port), PYTHONPATH=str(ROOT), FORWARDED_ALLOW_IPS="*")
    # cwd=tmp_path: no .env is read, so there is no API key and nothing calls Gemini.
    proc = subprocess.Popen(
        [part.format(port=port) for part in command],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"{base}/health", timeout=1).read()
                break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.fail("server did not start")
        _send(f"{base}/health?q={SECRET_TEXT}")
        _send(f"{base}/chat", json.dumps({"message": f"Which databases? {SECRET_TEXT}"}).encode())
        _send(f"{base}/chat", json.dumps({"message": ""}).encode())
        _send(f"{base}/{SECRET_TEXT}")
    finally:
        proc.terminate()
        output, _ = proc.communicate(timeout=10)

    assert_clean(output)
    assert "127.0.0.1" not in output.replace(f"http://127.0.0.1:{port}", "")  # no peer IPs
    # The readiness probe above sends no X-Forwarded-For; the 4 test requests do.
    # Without an API key both /chat calls get 503 (service unavailable beats validation).
    logged = [e for e in request_events(output) if e["forwarded_entries"] == 2]
    assert [e["status"] for e in logged] == [200, 503, 503, 404]
    assert len({e["ip_hash"] for e in logged}) == 1
