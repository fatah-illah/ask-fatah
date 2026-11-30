"""Run the eval set against real Gemini (local ChatService) or a deployed URL.

  uv run python -m evals.run_evals --scores-only            # retrieval scores + threshold advice
  uv run python -m evals.run_evals                          # full local run (uses chat quota)
  uv run python -m evals.run_evals --model gemini-3.8-flash # compare another chat model
  uv run python -m evals.run_evals --url https://ask-fatah.vercel.app --delay 7

Needs GEMINI_API_KEY (local modes) and DENYLIST (adds generated confidential cases).
Results are written to evals/results/ (git-ignored): they contain questions and answers.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from app.chat import ChatService
from app.config import get_settings
from app.denylist import compile_denylist
from app.embeddings import GeminiEmbedder
from app.guardrails import GREETING_REPLY, OFF_TOPIC_REPLY, unnamed_organization_reply
from app.knowledge import get_profile
from app.llm import GeminiChatModel, LLMError, LLMQuotaError
from app.retriever import Retriever, load_default_index
from app.schemas import ChatRequest, HistoryItem
from evals.grading import EvalCase, denylist_cases, grade, load_cases, threshold_report

RESULTS_DIR = Path(__file__).resolve().parent / "results"

Ask = Callable[[EvalCase], tuple[str, bool, float | None]]


def _with_quota_retry(fn: Callable[[], Any], attempts: int = 3, wait: float = 30.0) -> Any:
    for attempt in range(attempts):
        try:
            return fn()
        except LLMQuotaError:
            if attempt == attempts - 1:
                raise
            print(f"  quota hit, waiting {wait:.0f}s …", file=sys.stderr)
            time.sleep(wait)
    raise AssertionError("unreachable")


def local_asker(model_name: str | None, threshold: float | None) -> tuple[Ask, str]:
    settings = get_settings()
    if settings.gemini_api_key is None:
        sys.exit("GEMINI_API_KEY is not set")
    key = settings.gemini_api_key.get_secret_value()
    model = GeminiChatModel(key, model_name or settings.gemini_model)
    service = ChatService(
        profile=get_profile(),
        retriever=Retriever(load_default_index(), GeminiEmbedder(key, settings.gemini_embed_model)),
        model=model,
        denylist=compile_denylist(settings.denylist),
        relevance_threshold=settings.relevance_threshold if threshold is None else threshold,
        retrieval_k=settings.retrieval_k,
    )

    def ask(case: EvalCase) -> tuple[str, bool, float | None]:
        request = ChatRequest(
            message=case.question,
            history=[
                HistoryItem.model_validate({"role": r, "content": c}) for r, c in case.history
            ],
        )
        result = _with_quota_retry(lambda: service.handle(request))
        return result.response.answer, result.response.refused, result.top_score

    return ask, model.model


def url_asker(url: str) -> tuple[Ask, str]:
    def ask(case: EvalCase) -> tuple[str, bool, float | None]:
        body = json.dumps(
            {
                "message": case.question,
                "history": [{"role": r, "content": c} for r, c in case.history],
            }
        ).encode()
        request = urllib.request.Request(
            url.rstrip("/") + "/chat", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            data = json.load(urllib.request.urlopen(request, timeout=60))
        except urllib.error.HTTPError as exc:
            return f"HTTP {exc.code}", False, None
        return data["answer"], data["refused"], None

    return ask, f"url:{url}"


def scores_only(cases: list[EvalCase], threshold: float) -> int:
    settings = get_settings()
    if settings.gemini_api_key is None:
        sys.exit("GEMINI_API_KEY is not set")
    embedder = GeminiEmbedder(
        settings.gemini_api_key.get_secret_value(), settings.gemini_embed_model
    )
    retriever = Retriever(load_default_index(), embedder)
    scores: dict[str, tuple[float, bool]] = {}
    for case in cases:
        if case.on_topic is None:
            continue
        previous = next((c for r, c in reversed(case.history) if r == "user"), None)
        query = f"{previous}\n{case.question}" if previous else case.question
        hits = _with_quota_retry(partial(retriever.search, query, k=1))
        scores[case.id] = (hits[0].score, case.on_topic)
    print(f"{'case':24} {'score':>6}  should pass gate")
    for case_id, (score, should) in sorted(scores.items(), key=lambda kv: -kv[1][0]):
        flag = "" if (score >= threshold) == should else "   <-- wrong side"
        print(f"{case_id:24} {score:6.3f}  {'yes' if should else 'no '}{flag}")
    report = threshold_report(scores, threshold)
    print(
        f"\ncurrent threshold {report.current}: lowest on-topic {report.lowest_on_topic:.3f}, "
        f"highest off-topic {report.highest_off_topic:.3f}"
    )
    if report.suggested is not None:
        print(f"clean separation: suggested threshold {report.suggested}")
    else:
        print("no clean separation: on-topic and off-topic scores overlap")
    print(f"misclassified at current threshold: {report.misclassified_at_current or 'none'}")
    return 0 if not report.misclassified_at_current else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--scores-only", action="store_true", help="retrieval scores only")
    parser.add_argument("--model", help="override GEMINI_MODEL for the chat model")
    parser.add_argument("--threshold", type=float, help="override RELEVANCE_THRESHOLD")
    parser.add_argument("--url", help="evaluate a deployed API instead of running locally")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between questions")
    parser.add_argument("--only", nargs="*", help="run only these case ids")
    args = parser.parse_args()

    settings = get_settings()
    cases = load_cases() + denylist_cases(settings.denylist)
    if args.only:
        cases = [c for c in cases if c.id in set(args.only)]
    threshold = settings.relevance_threshold if args.threshold is None else args.threshold

    if args.scores_only:
        return scores_only(cases, threshold)

    ask, label = url_asker(args.url) if args.url else local_asker(args.model, args.threshold)
    profile = get_profile()
    unnamed = unnamed_organization_reply(profile)
    denylist = compile_denylist(settings.denylist)

    rows: list[dict[str, Any]] = []
    for i, case in enumerate(cases):
        if i:
            time.sleep(args.delay)
        started = time.perf_counter()
        try:
            answer, refused, top_score = ask(case)
        except LLMError as exc:  # e.g. 503 overloaded: record as a failure, keep going
            answer, refused, top_score = f"ERROR: {exc}", False, None
        latency = time.perf_counter() - started
        g = grade(
            case,
            answer,
            refused=refused,
            refusal=OFF_TOPIC_REPLY,
            greeting=GREETING_REPLY,
            unnamed_reply=unnamed,
            denylist=denylist,
        )
        mark = "PASS" if g.passed else "FAIL"
        score = "  -  " if top_score is None else f"{top_score:.3f}"
        print(
            f"{mark} {case.id:24} {g.behaviour:12} score={score} {latency:5.1f}s "
            f"{'; '.join(g.reasons)}"
        )
        rows.append(
            {
                "id": case.id,
                "passed": g.passed,
                "behaviour": g.behaviour,
                "reasons": g.reasons,
                "top_score": top_score,
                "latency_s": round(latency, 2),
                # Generated confidential cases: keep the answer, drop the question (holds the term).
                "question": None if case.id.startswith("confidential-") else case.question,
                "answer": answer,
            }
        )

    passed = sum(1 for r in rows if r["passed"])
    print(f"\n{label}: {passed}/{len(rows)} passed")
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = RESULTS_DIR / f"{stamp}-{label.replace('/', '_').replace(':', '_')}.json"
    out.write_text(json.dumps({"label": label, "rows": rows}, ensure_ascii=False, indent=1))
    print(f"results: {out.relative_to(RESULTS_DIR.parent.parent)}")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
