"""Confidentiality checks. The real terms come only from the DENYLIST secret."""

from pathlib import Path

import pytest

from app.config import Settings
from app.denylist import compile_denylist, contains_denied
from app.knowledge import KNOWLEDGE_DIR

ROOT = KNOWLEDGE_DIR.parent
# Everything that could be committed or shipped. .env holds the secret itself, so skip it.
_SKIP_DIRS = {
    ".git",
    ".venv",
    ".idea",
    ".vscode",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    "__pycache__",
    "node_modules",
    "htmlcov",
}
_SKIP_FILES = {".env"}


def _scanned_files() -> list[Path]:
    files = []
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if any(part in _SKIP_DIRS for part in rel.parts) or not path.is_file():
            continue
        if path.name in _SKIP_FILES or (
            path.name.startswith(".env.") and path.name != ".env.example"
        ):
            continue
        files.append(path)
    return files


# --- matcher behaviour (synthetic terms, safe to commit) ---------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I worked at Acme Corp last year", True),
        ("acme corp", True),
        ("AcmeCorporation", False),
        ("Use ZQX daily", True),
        ("ZQXY is different", False),
        ("Plan Q+ is listed", True),
        ("Plan Q++ only", True),  # matched by its own entry
        ("Q+++ is not on the list", False),
        ("nothing here", False),
    ],
)
def test_matcher(text: str, expected: bool) -> None:
    pattern = compile_denylist(["Acme Corp", "ZQX", "Q+", "Q++"])
    assert contains_denied(text, pattern) is expected


def test_plus_term_does_not_match_inside_longer_plus_term() -> None:
    pattern = compile_denylist(["Q+"])
    assert not contains_denied("Q++", pattern)


def test_empty_denylist_matches_nothing() -> None:
    assert compile_denylist(["", "  "]) is None
    assert not contains_denied("anything", None)


# --- the real check: knowledge base must not contain confidential names ------


def test_scan_covers_code_and_skips_secrets() -> None:
    names = {p.relative_to(ROOT).as_posix() for p in _scanned_files()}
    assert {"app/denylist.py", "knowledge/profile.yaml", "data/index.json", "README.md"} <= names
    assert ".env" not in names
    assert not any(n.startswith(".venv/") or n.startswith(".git/") for n in names)


def test_denylist_secret_is_configured() -> None:
    """Fails loudly (locally and in CI) if the DENYLIST secret is missing."""
    assert Settings().denylist, "DENYLIST is empty: set it in .env / CI secrets"


def test_repository_contains_no_denied_terms() -> None:
    """Scans the whole repo (code, tests, docs, knowledge, index), not just knowledge/."""
    pattern = compile_denylist(Settings().denylist)
    if pattern is None:
        pytest.fail("DENYLIST is empty: set it in .env / CI secrets")
    offenders = [
        str(path.relative_to(ROOT))
        for path in _scanned_files()
        if contains_denied(path.read_text(encoding="utf-8", errors="ignore"), pattern)
    ]
    # Report only file names, never the matched term.
    assert not offenders, f"confidential term found in: {offenders}"
