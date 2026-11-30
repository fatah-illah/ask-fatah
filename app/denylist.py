"""Detect confidential names (current employers/clients) in text.

The terms come only from the DENYLIST secret and are never stored in the repo.
Matching is case-insensitive and whole-word. Because "+" is not a word character,
the boundaries also exclude "+" so that "C+" does not match inside "C++".
"""

import re
from collections.abc import Iterable

_BOUNDARY_CHARS = r"\w+"


def compile_denylist(terms: Iterable[str]) -> re.Pattern[str] | None:
    cleaned = sorted({t.strip() for t in terms if t.strip()}, key=len, reverse=True)
    if not cleaned:
        return None
    alternation = "|".join(re.escape(t) for t in cleaned)
    return re.compile(
        rf"(?<![{_BOUNDARY_CHARS}])(?:{alternation})(?![{_BOUNDARY_CHARS}])", re.IGNORECASE
    )


def contains_denied(text: str, pattern: re.Pattern[str] | None) -> bool:
    return pattern is not None and pattern.search(text) is not None
