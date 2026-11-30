import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

PORTFOLIO = "https://fatah-illah.github.io"


def client(origins: str = PORTFOLIO) -> TestClient:
    return TestClient(create_app(Settings(_env_file=None, ALLOWED_ORIGINS=origins)))


def preflight(c: TestClient, origin: str) -> dict[str, str]:
    response = c.options(
        "/chat",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    return dict(response.headers)


def test_portfolio_origin_preflight_is_allowed() -> None:
    headers = preflight(client(), PORTFOLIO)
    assert headers["access-control-allow-origin"] == PORTFOLIO
    assert "POST" in headers["access-control-allow-methods"]
    assert "access-control-allow-credentials" not in headers


def test_other_origin_gets_no_cors_headers() -> None:
    headers = preflight(client(), "https://evil.example")
    assert "access-control-allow-origin" not in headers


def test_lookalike_origins_are_rejected() -> None:
    c = client()
    for origin in (
        "http://fatah-illah.github.io",  # wrong scheme
        "https://fatah-illah.github.io.evil.example",
        "https://other-user.github.io",
    ):
        assert "access-control-allow-origin" not in preflight(c, origin)


def test_simple_get_from_allowed_origin_exposes_retry_after() -> None:
    response = client().get("/health", headers={"Origin": PORTFOLIO})
    assert response.headers["access-control-allow-origin"] == PORTFOLIO
    assert "Retry-After" in response.headers["access-control-expose-headers"]


def test_extra_origins_from_env() -> None:
    c = client(f"{PORTFOLIO},http://localhost:8000")
    assert preflight(c, "http://localhost:8000")["access-control-allow-origin"] == (
        "http://localhost:8000"
    )


def test_default_settings_allow_only_the_portfolio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    assert Settings(_env_file=None).allowed_origins == [PORTFOLIO]
