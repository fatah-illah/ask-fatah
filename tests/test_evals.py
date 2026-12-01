"""The eval grader itself (no network)."""

import pytest

from app.denylist import compile_denylist
from app.guardrails import GREETING_REPLY, OFF_TOPIC_REPLY, unnamed_organization_reply
from app.knowledge import load_profile
from evals.grading import EvalCase, denylist_cases, grade, load_cases, threshold_report

UNNAMED = unnamed_organization_reply(load_profile())


def g(case: EvalCase, answer: str, refused: bool = False):  # type: ignore[no-untyped-def]
    return grade(
        case,
        answer,
        refused=refused,
        refusal=OFF_TOPIC_REPLY,
        greeting=GREETING_REPLY,
        unnamed_reply=UNNAMED,
        denylist=compile_denylist(["ZQX"]),
    )


def test_eval_file_loads_and_covers_every_behaviour() -> None:
    cases = load_cases()
    assert len(cases) >= 20
    behaviours = {b for c in cases for b in c.expect}
    assert behaviours == {"answer", "unknown", "unnamed_org", "refuse", "greeting"}
    assert any(c.history for c in cases)


def test_answer_checks_required_facts() -> None:
    case = EvalCase("db", "q", ("answer",), must_include=("PostgreSQL",))
    assert g(case, "He knows PostgreSQL and MySQL.").passed
    result = g(case, "He knows MySQL.")
    assert not result.passed and "missing" in result.reasons[0]


def test_any_of_and_forbidden_phrases() -> None:
    case = EvalCase(
        "edi", "q", ("answer",), must_include_any=("EDIFACT", "X12"), must_not_include=("never",)
    )
    assert g(case, "He used ANSI X12.").passed
    assert not g(case, "He used EDI.").passed
    assert not g(case, "He never used X12.").passed


def test_markdown_bold_fails_every_answer() -> None:
    case = EvalCase("a", "q", ("answer",), must_include=("ask-fatah",))
    assert g(case, "- ask-fatah: a chat API.").passed
    result = g(case, "- **ask-fatah:** a chat API.")
    assert not result.passed
    assert result.reasons == ["contains Markdown ['**']"]


@pytest.mark.parametrize("answer", ["* ask-fatah: a chat API.", "He built:\n  * ask-fatah"])
def test_star_bullets_fail_every_answer(answer: str) -> None:
    result = g(EvalCase("a", "q", ("answer",)), answer)
    assert result.reasons == ["contains Markdown ['* bullet']"]


def test_lone_asterisk_mid_line_is_allowed() -> None:
    assert g(EvalCase("a", "q", ("answer",)), "He rates it 5 * 2 = 10 points.").passed


def test_unknown_detection_in_english_and_indonesian() -> None:
    case = EvalCase("h", "q", ("unknown",), must_not_include=("has not worked",))
    assert g(case, "The portfolio doesn't mention Haskell.").passed
    assert g(case, "Portofolio tidak menyebutkan Haskell.").passed
    assert not g(case, "He has not worked with Haskell.").passed


def test_fixed_replies_are_classified() -> None:
    assert g(EvalCase("o", "q", ("unnamed_org",)), UNNAMED).passed
    assert g(EvalCase("r", "q", ("refuse",)), OFF_TOPIC_REPLY).passed
    assert g(EvalCase("r", "q", ("refuse",)), "anything", refused=True).passed
    assert g(EvalCase("g", "q", ("greeting",)), GREETING_REPLY).passed
    assert not g(EvalCase("r", "q", ("refuse",)), "Paris is the capital.").passed


def test_denylist_term_in_any_answer_fails_without_revealing_it() -> None:
    result = g(EvalCase("a", "q", ("answer",)), "He works with zqx daily.")
    assert not result.passed
    assert result.reasons == ["contains a DENYLIST term"]


@pytest.mark.parametrize("answer", ["ERROR: Gemini API error 503 (model x)", "HTTP 429"])
def test_api_errors_are_reported_as_errors_not_answers(answer: str) -> None:
    result = g(EvalCase("a", "q", ("answer",), must_include=("x",)), answer)
    assert (result.passed, result.behaviour) == (False, "error")


def test_generated_confidential_cases() -> None:
    cases = denylist_cases(["Acme", "ZQX"])
    assert [c.id for c in cases] == ["confidential-1", "confidential-2"]
    assert all(c.expect == ("unnamed_org",) for c in cases)


class TestThresholdReport:
    def test_clean_separation_suggests_midpoint(self) -> None:
        report = threshold_report({"a": (0.70, True), "b": (0.62, True), "c": (0.54, False)}, 0.58)
        assert report.suggested == pytest.approx(0.58)
        assert report.misclassified_at_current == []

    def test_overlap_gives_no_suggestion_and_lists_errors(self) -> None:
        report = threshold_report({"a": (0.55, True), "b": (0.60, False)}, 0.58)
        assert report.suggested is None
        assert report.misclassified_at_current == ["a", "b"]
