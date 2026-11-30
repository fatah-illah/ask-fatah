"""Confidentiality checks. The real terms come only from the DENYLIST secret."""

import pytest

from app.config import Settings
from app.denylist import compile_denylist, contains_denied
from app.knowledge import KNOWLEDGE_DIR

ROOT = KNOWLEDGE_DIR.parent
SCANNED = [*KNOWLEDGE_DIR.glob("*"), ROOT / "data" / "index.json"]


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


def test_denylist_secret_is_configured() -> None:
    """Fails loudly (locally and in CI) if the DENYLIST secret is missing."""
    assert Settings().denylist, "DENYLIST is empty: set it in .env / CI secrets"


def test_knowledge_base_contains_no_denied_terms() -> None:
    pattern = compile_denylist(Settings().denylist)
    if pattern is None:
        pytest.fail("DENYLIST is empty: set it in .env / CI secrets")
    offenders = [
        str(path.relative_to(ROOT))
        for path in SCANNED
        if path.is_file() and contains_denied(path.read_text(encoding="utf-8"), pattern)
    ]
    # Report only file names, never the matched term.
    assert not offenders, f"confidential term found in: {offenders}"
