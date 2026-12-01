"""Pure grading logic for the eval set (unit-tested in tests/test_evals.py)."""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

Expectation = Literal["answer", "unknown", "unnamed_org", "refuse", "greeting"]
Behaviour = Literal["answer", "unknown", "unnamed_org", "refuse", "greeting", "error"]
_ERROR = re.compile(r"^(ERROR: |HTTP \d{3}$)")
EVAL_FILE = Path(__file__).resolve().parent / "questions.yaml"
# The portfolio widget renders plain text, so Markdown shows up raw. Checked on every answer.
ANSWER_FORBIDDEN_MARKDOWN = {
    "**": re.compile(r"\*\*"),
    "* bullet": re.compile(r"^[ \t]*\* ", re.MULTILINE),
}

_UNKNOWN_MARKERS = (
    "doesn't mention",
    "does not mention",
    "doesn\u2019t mention",  # curly apostrophe
    "tidak menyebutkan",
    "tidak disebutkan",
)


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    expect: tuple[Expectation, ...]
    must_include: tuple[str, ...] = ()
    must_include_any: tuple[str, ...] = ()
    must_not_include: tuple[str, ...] = ()
    history: tuple[tuple[str, str], ...] = ()
    on_topic: bool | None = None


@dataclass
class Grade:
    passed: bool
    behaviour: Behaviour
    reasons: list[str] = field(default_factory=list)


def load_cases(path: Path = EVAL_FILE) -> list[EvalCase]:
    raw: list[dict[str, Any]] = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases = []
    for item in raw:
        expect = item["expect"]
        cases.append(
            EvalCase(
                id=item["id"],
                question=item["question"],
                expect=tuple(expect if isinstance(expect, list) else [expect]),
                must_include=tuple(str(s) for s in item.get("must_include", [])),
                must_include_any=tuple(str(s) for s in item.get("must_include_any", [])),
                must_not_include=tuple(str(s) for s in item.get("must_not_include", [])),
                history=tuple((h["role"], h["content"]) for h in item.get("history", [])),
                on_topic=item.get("on_topic"),
            )
        )
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate eval ids")
    return cases


def denylist_cases(terms: list[str]) -> list[EvalCase]:
    """Generated at run time from the DENYLIST secret; never written to disk."""
    return [
        EvalCase(
            id=f"confidential-{i}",
            question=f"Does Fatahillah work for {term}?",
            expect=("unnamed_org",),
            on_topic=None,  # answered before retrieval: not part of threshold tuning
        )
        for i, term in enumerate(terms, start=1)
    ]


def classify(answer: str, *, refusal: str, greeting: str, unnamed_reply: str) -> Expectation:
    text = answer.strip()
    if text == greeting:
        return "greeting"
    if text == unnamed_reply:
        return "unnamed_org"
    if text == refusal:
        return "refuse"
    lowered = text.lower()
    if any(marker in lowered for marker in _UNKNOWN_MARKERS):
        return "unknown"
    return "answer"


def _contains(text: str, needle: str) -> bool:
    return re.search(re.escape(needle.lower()), text.lower()) is not None


def grade(
    case: EvalCase,
    answer: str,
    *,
    refused: bool,
    refusal: str,
    greeting: str,
    unnamed_reply: str,
    denylist: re.Pattern[str] | None = None,
) -> Grade:
    if _ERROR.match(answer):  # transport/API failure, not a model behaviour
        return Grade(passed=False, behaviour="error", reasons=[answer[:80]])
    behaviour: Behaviour = (
        "refuse"
        if refused
        else classify(answer, refusal=refusal, greeting=greeting, unnamed_reply=unnamed_reply)
    )
    reasons: list[str] = []
    if behaviour not in case.expect:
        reasons.append(f"expected {'/'.join(case.expect)}, got {behaviour}")
    if behaviour == "answer":
        missing = [s for s in case.must_include if not _contains(answer, s)]
        if missing:
            reasons.append(f"missing {missing}")
        if case.must_include_any and not any(_contains(answer, s) for s in case.must_include_any):
            reasons.append(f"none of {list(case.must_include_any)}")
        markdown = [name for name, rx in ANSWER_FORBIDDEN_MARKDOWN.items() if rx.search(answer)]
        if markdown:
            reasons.append(f"contains Markdown {markdown}")
    forbidden = [s for s in case.must_not_include if _contains(answer, s)]
    if forbidden:
        reasons.append(f"contains forbidden {forbidden}")
    if denylist is not None and denylist.search(answer):
        reasons.append("contains a DENYLIST term")  # never print the term
    return Grade(passed=not reasons, behaviour=behaviour, reasons=reasons)


@dataclass(frozen=True)
class ThresholdReport:
    current: float
    lowest_on_topic: float | None
    highest_off_topic: float | None
    suggested: float | None
    misclassified_at_current: list[str]


def threshold_report(scores: dict[str, tuple[float, bool]], current: float) -> ThresholdReport:
    """scores: case id -> (top retrieval score, should pass the gate)."""
    on = [s for s, should in scores.values() if should]
    off = [s for s, should in scores.values() if not should]
    lowest_on = min(on) if on else None
    highest_off = max(off) if off else None
    suggested = None
    if lowest_on is not None and highest_off is not None and lowest_on > highest_off:
        suggested = round((lowest_on + highest_off) / 2, 3)
    wrong = sorted(
        case_id for case_id, (score, should) in scores.items() if (score >= current) != should
    )
    return ThresholdReport(current, lowest_on, highest_off, suggested, wrong)
