import pytest

from app.config import Settings


def test_csv_env_vars_are_split_and_trimmed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://a.example, http://localhost:8000 ,")
    monkeypatch.setenv("DENYLIST", "Foo Corp, Bar")
    settings = Settings(_env_file=None)
    assert settings.allowed_origins == ["https://a.example", "http://localhost:8000"]
    assert settings.denylist == ["Foo Corp", "Bar"]


def test_defaults_are_production_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("ALLOWED_ORIGINS", "DENYLIST", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    settings = Settings(_env_file=None)
    assert settings.allowed_origins == ["https://fatah-illah.github.io"]
    assert settings.gemini_api_key is None


def test_secrets_are_not_exposed_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "key-value-123")
    monkeypatch.setenv("DENYLIST", "Hidden Name")
    settings = Settings(_env_file=None)
    assert "key-value-123" not in repr(settings)
    assert "Hidden Name" not in repr(settings)
