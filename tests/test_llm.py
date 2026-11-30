"""GeminiChatModel tool loop, driven by a fake SDK client (no network)."""

from typing import Any

import pytest
from google.genai import errors, types

from app.llm import ChatMessage, GeminiChatModel, LLMError, LLMQuotaError
from app.tools import TOOL_DECLARATIONS, call_tool


def _usage(prompt: int, out: int) -> types.GenerateContentResponseUsageMetadata:
    return types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt, candidates_token_count=out
    )


def text_response(text: str, prompt: int = 10, out: int = 5) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(content=types.Content(role="model", parts=[types.Part(text=text)]))
        ],
        usage_metadata=_usage(prompt, out),
    )


def call_response(name: str, args: dict[str, Any]) -> types.GenerateContentResponse:
    part = types.Part(function_call=types.FunctionCall(name=name, args=args))
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))],
        usage_metadata=_usage(20, 3),
    )


class FakeModels:
    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.requests: list[tuple[list[Any], types.GenerateContentConfig]] = []

    def generate_content(
        self, *, model: str, contents: list[Any], config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        self.requests.append((list(contents), config))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        assert isinstance(item, types.GenerateContentResponse)
        return item


class FakeClient:
    def __init__(self, script: list[Any]) -> None:
        self.models = FakeModels(script)


def make_model(script: list[Any], max_tool_rounds: int = 3) -> tuple[GeminiChatModel, FakeModels]:
    client = FakeClient(script)
    model = GeminiChatModel("unused", "fake-model", client=client, max_tool_rounds=max_tool_rounds)
    return model, client.models


def generate(
    model: GeminiChatModel, message: str = "hi", history: list[ChatMessage] | None = None
) -> Any:
    return model.generate(
        system="SYSTEM",
        history=history or [],
        message=message,
        tool_declarations=TOOL_DECLARATIONS,
        execute_tool=call_tool,
    )


def _mode(config: types.GenerateContentConfig) -> Any:
    assert config.tool_config and config.tool_config.function_calling_config
    return config.tool_config.function_calling_config.mode


def test_plain_answer() -> None:
    model, fake = make_model([text_response("Hello!", 12, 4)])
    result = generate(model)
    assert result.text == "Hello!"
    assert result.tool_calls == []
    assert (result.input_tokens, result.output_tokens) == (12, 4)
    assert len(fake.requests) == 1


def test_config_sends_system_tools_and_disables_afc() -> None:
    model, fake = make_model([text_response("ok")])
    generate(model)
    config = fake.requests[0][1]
    assert config.system_instruction == "SYSTEM"
    assert config.automatic_function_calling and config.automatic_function_calling.disable
    assert config.tools
    declared = {fd.name for fd in config.tools[0].function_declarations or []}  # type: ignore[union-attr]
    assert declared == {"get_experience", "get_skills", "get_contact"}
    assert _mode(config) == types.FunctionCallingConfigMode.AUTO


def test_history_roles_are_mapped() -> None:
    model, fake = make_model([text_response("ok")])
    generate(model, "third", [ChatMessage("user", "first"), ChatMessage("assistant", "second")])
    contents = fake.requests[0][0]
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[-1].parts[0].text == "third"


def test_tool_round_trip() -> None:
    model, fake = make_model(
        [call_response("get_skills", {"category": "Databases"}), text_response("PostgreSQL…")]
    )
    result = generate(model, "Which databases?")
    assert result.text == "PostgreSQL…"
    assert [(c.name, c.args) for c in result.tool_calls] == [
        ("get_skills", {"category": "Databases"})
    ]
    assert (result.input_tokens, result.output_tokens) == (30, 8)

    second_contents = fake.requests[1][0]
    model_turn, tool_turn = second_contents[-2], second_contents[-1]
    assert model_turn.role == "model" and model_turn.parts[0].function_call.name == "get_skills"
    assert tool_turn.role == "user"
    response = tool_turn.parts[0].function_response
    assert response.name == "get_skills"
    assert "PostgreSQL" in response.response["skills"]["Databases"]


def test_tool_errors_are_returned_to_the_model_not_raised() -> None:
    model, fake = make_model([call_response("drop_tables", {}), text_response("Sorry.")])
    assert generate(model).text == "Sorry."
    tool_turn = fake.requests[1][0][-1]
    assert "error" in tool_turn.parts[0].function_response.response


def test_tool_rounds_are_capped_then_tools_disabled() -> None:
    script: list[Any] = [call_response("get_contact", {}) for _ in range(2)]
    script.append(text_response("Final answer"))
    model, fake = make_model(script, max_tool_rounds=2)
    result = generate(model)
    assert result.text == "Final answer"
    assert len(result.tool_calls) == 2
    modes = [_mode(cfg) for _, cfg in fake.requests]
    assert modes == [
        types.FunctionCallingConfigMode.AUTO,
        types.FunctionCallingConfigMode.AUTO,
        types.FunctionCallingConfigMode.NONE,
    ]


def test_quota_error() -> None:
    model, _ = make_model([errors.ClientError(429, {"error": {"message": "quota"}})])
    with pytest.raises(LLMQuotaError):
        generate(model)


def test_server_error() -> None:
    model, _ = make_model([errors.ServerError(503, {"error": {"message": "busy"}})])
    with pytest.raises(LLMError) as info:
        generate(model)
    assert not isinstance(info.value, LLMQuotaError)


def test_network_error_is_wrapped() -> None:
    model, _ = make_model([TimeoutError("slow")])
    with pytest.raises(LLMError, match="TimeoutError"):
        generate(model)


def test_empty_answer_is_an_error() -> None:
    model, _ = make_model([text_response("   ")])
    with pytest.raises(LLMError, match="empty"):
        generate(model)
