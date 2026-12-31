import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from app.core.config import Settings
from app.core.errors import LLMResponseError, LLMUnavailableError
from app.llm.client import ImagePart, TextPart
from app.llm.openai_client import OpenAILLMClient, create_llm_client

pytestmark = pytest.mark.anyio


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    score: float = Field(ge=0.0, le=1.0)


Handler = Callable[[httpx.Request], httpx.Response]


def _completion(
    content: str | None, *, refusal: str | None = None, finish_reason: str = "stop"
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-test",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason,
                    "message": {"role": "assistant", "content": content, "refusal": refusal},
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )


def _client(handler: Handler, temperature: float | None = 0.0) -> OpenAILLMClient:
    sdk = AsyncOpenAI(
        api_key="sk-test",
        base_url="https://llm.test/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return OpenAILLMClient(sdk, model="gpt-test", temperature=temperature)


async def _generate(client: OpenAILLMClient) -> Answer:
    return await client.generate_structured(
        instructions="Label it.",
        content=[TextPart("hello"), ImagePart(b"\x89PNG", detail="low")],
        response_model=Answer,
    )


async def test_returns_parsed_response_and_sends_strict_schema() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer sk-test"
        requests.append(json.loads(request.content))
        return _completion('{"label": "invoice", "score": 0.9}')

    answer = await _generate(_client(handler))

    assert answer == Answer(label="invoice", score=0.9)
    [body] = requests
    assert body["model"] == "gpt-test"
    assert body["temperature"] == 0.0
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["response_format"]["json_schema"]["schema"]["additionalProperties"] is False
    assert body["messages"][0] == {"role": "system", "content": "Label it."}
    assert body["messages"][1]["content"] == [
        {"type": "text", "text": "hello"},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,iVBORw==", "detail": "low"},
        },
    ]


async def test_temperature_is_omitted_when_not_configured() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _completion('{"label": "x", "score": 0.1}')

    await _generate(_client(handler, temperature=None))

    assert "temperature" not in bodies[0]


@pytest.mark.parametrize(
    "response",
    [
        _completion(None, refusal="I can't help with that."),
        _completion('{"label": "x", "score": 7}'),
        _completion('{"label": "x"', finish_reason="length"),
        _completion(None, finish_reason="content_filter"),
    ],
    ids=["refusal", "schema-violation", "truncated", "content-filter"],
)
async def test_unusable_answers_raise_response_error(response: httpx.Response) -> None:
    with pytest.raises(LLMResponseError):
        await _generate(_client(lambda _: response))


@pytest.mark.parametrize("status_code", [400, 401, 429, 500, 503])
async def test_http_errors_raise_unavailable(status_code: int) -> None:
    response = httpx.Response(status_code, json={"error": {"message": "nope"}})

    with pytest.raises(LLMUnavailableError) as exc_info:
        await _generate(_client(lambda _: response))

    assert "nope" not in exc_info.value.message


async def test_connection_errors_raise_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(LLMUnavailableError):
        await _generate(_client(handler))


def test_no_client_without_api_key(settings: Settings) -> None:
    assert create_llm_client(settings) is None
    assert create_llm_client(settings.model_copy(update={"openai_api_key": SecretStr(" ")})) is None


async def test_client_is_built_from_settings(settings: Settings) -> None:
    client = create_llm_client(
        settings.model_copy(update={"openai_api_key": SecretStr("sk-configured")})
    )

    assert isinstance(client, OpenAILLMClient)
    await client.aclose()
