"""Chat LLM layer: a small Protocol plus a Gemini implementation with a manual tool loop.

The chat orchestration (step 6) depends only on `ChatModel`, so tests use a fake.
Gemini's automatic function calling is disabled: we execute tools ourselves through
`app.tools.call_tool`, cap the number of tool rounds, and record every call.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

JSONDict = dict[str, Any]
ToolExecutor = Callable[[str, JSONDict], JSONDict]

DEFAULT_MAX_TOOL_ROUNDS = 3


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    text: str


@dataclass(frozen=True)
class ToolCallRecord:
    name: str
    args: JSONDict


@dataclass
class LLMResult:
    text: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


class LLMError(Exception):
    """The model could not produce an answer (network, server, bad response)."""


class LLMQuotaError(LLMError):
    """The provider rejected the call for rate/quota reasons (HTTP 429)."""


class ChatModel(Protocol):
    model: str

    def generate(
        self,
        *,
        system: str,
        history: Sequence[ChatMessage],
        message: str,
        tool_declarations: Sequence[JSONDict],
        execute_tool: ToolExecutor,
    ) -> LLMResult: ...


class GeminiChatModel:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
        timeout_seconds: float = 30.0,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        client: Any = None,  # injectable for tests
    ) -> None:
        from google import genai
        from google.genai import types

        self.model = model
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._max_tool_rounds = max_tool_rounds
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
        )

    def _config(self, system: str, tool_declarations: Sequence[JSONDict], allow_tools: bool) -> Any:
        from google.genai import types

        tools = [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name=d["name"],
                        description=d["description"],
                        parameters_json_schema=d["parameters"],
                    )
                    for d in tool_declarations
                ]
            )
        ]
        mode = (
            types.FunctionCallingConfigMode.AUTO
            if allow_tools
            else types.FunctionCallingConfigMode.NONE
        )
        return types.GenerateContentConfig(
            system_instruction=system,
            tools=tools,  # always sent; NONE mode forbids calls on the final round
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode=mode)
            ),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=self._temperature,
            max_output_tokens=self._max_output_tokens,
        )

    def _call(self, contents: list[Any], config: Any) -> Any:
        from google.genai import errors

        try:
            return self._client.models.generate_content(
                model=self.model, contents=contents, config=config
            )
        except errors.APIError as exc:
            if exc.code == 429:
                raise LLMQuotaError("Gemini quota or rate limit exceeded") from exc
            raise LLMError(f"Gemini API error {exc.code} (model {self.model})") from exc
        except Exception as exc:  # network errors, timeouts
            raise LLMError(f"Gemini call failed: {type(exc).__name__}") from exc

    def generate(
        self,
        *,
        system: str,
        history: Sequence[ChatMessage],
        message: str,
        tool_declarations: Sequence[JSONDict],
        execute_tool: ToolExecutor,
    ) -> LLMResult:
        from google.genai import types

        contents: list[Any] = [
            types.Content(
                role="model" if m.role == "assistant" else "user",
                parts=[types.Part.from_text(text=m.text)],
            )
            for m in history
        ]
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=message)]))
        result = LLMResult(text="")

        for round_number in range(self._max_tool_rounds + 1):
            allow_tools = round_number < self._max_tool_rounds
            response = self._call(contents, self._config(system, tool_declarations, allow_tools))
            usage = response.usage_metadata
            if usage is not None:
                result.input_tokens += usage.prompt_token_count or 0
                result.output_tokens += (usage.candidates_token_count or 0) + (
                    usage.thoughts_token_count or 0
                )

            calls = response.function_calls or []
            if not calls or not allow_tools:
                result.text = (response.text or "").strip()
                if not result.text:
                    raise LLMError("Gemini returned an empty answer")
                return result

            # Keep the model turn exactly as returned (preserves thought signatures).
            contents.append(response.candidates[0].content)
            response_parts = []
            for call in calls:
                name = call.name or ""
                args = dict(call.args or {})
                result.tool_calls.append(ToolCallRecord(name, args))
                response_parts.append(
                    types.Part.from_function_response(name=name, response=execute_tool(name, args))
                )
            contents.append(types.Content(role="user", parts=response_parts))

        raise LLMError("tool loop ended without an answer")  # unreachable in practice
