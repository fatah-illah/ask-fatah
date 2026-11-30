"""Ask Gemini one question with the real tools, using a minimal system prompt.

Usage:  uv run python -m scripts.smoke_llm "Which databases does he know?"
This is a manual check of the LLM layer only; guardrails and retrieval arrive in step 6.
"""

import sys

from app.config import get_settings
from app.llm import GeminiChatModel, LLMError
from app.tools import TOOL_DECLARATIONS, call_tool

SYSTEM = (
    "You answer questions about Fatahillah, a software engineer, using only the tools "
    "provided. If the tools do not contain the answer, say you don't know."
)


def main() -> int:
    question = " ".join(sys.argv[1:]) or "Which databases does he know?"
    settings = get_settings()
    if settings.gemini_api_key is None:
        print("GEMINI_API_KEY is not set (.env or environment).", file=sys.stderr)
        return 1
    model = GeminiChatModel(settings.gemini_api_key.get_secret_value(), settings.gemini_model)
    try:
        result = model.generate(
            system=SYSTEM,
            history=[],
            message=question,
            tool_declarations=TOOL_DECLARATIONS,
            execute_tool=call_tool,
        )
    except LLMError as exc:
        print(f"LLM error: {exc}", file=sys.stderr)
        return 2
    print(f"model:  {model.model}")
    print(f"tools:  {[(c.name, c.args) for c in result.tool_calls]}")
    print(f"tokens: in={result.input_tokens} out={result.output_tokens}")
    print(f"answer: {result.text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
