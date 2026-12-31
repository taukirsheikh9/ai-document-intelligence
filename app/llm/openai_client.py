"""OpenAI implementation of :class:`LLMClient` using strict structured outputs."""

import base64
import logging
from collections.abc import Sequence

import openai
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionContentPartParam, ChatCompletionMessageParam
from pydantic import BaseModel, ValidationError

from app.core.config import Settings
from app.core.errors import LLMResponseError, LLMUnavailableError
from app.llm.client import ContentPart, ImagePart, TextPart

logger = logging.getLogger(__name__)


def _to_openai_part(part: ContentPart) -> ChatCompletionContentPartParam:
    match part:
        case TextPart(text=text):
            return {"type": "text", "text": text}
        case ImagePart(data=data, media_type=media_type, detail=detail):
            encoded = base64.b64encode(data).decode("ascii")
            return {
                "type": "image_url",
                "image_url": {"url": f"data:{media_type};base64,{encoded}", "detail": detail},
            }


class OpenAILLMClient:
    """Calls the Chat Completions API with a Pydantic ``response_format`` (strict JSON schema),
    so responses are guaranteed to be schema-shaped and are re-validated by Pydantic."""

    def __init__(self, client: AsyncOpenAI, *, model: str, temperature: float | None = None):
        self._client = client
        self._model = model
        self._temperature = temperature

    async def generate_structured[T: BaseModel](
        self,
        *,
        instructions: str,
        content: Sequence[ContentPart],
        response_model: type[T],
    ) -> T:
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": [_to_openai_part(part) for part in content]},
        ]
        temperature = openai.NOT_GIVEN if self._temperature is None else self._temperature
        schema_name = response_model.__name__

        try:
            completion = await self._client.chat.completions.parse(
                model=self._model,
                messages=messages,
                response_format=response_model,
                temperature=temperature,
            )
        except (openai.LengthFinishReasonError, openai.ContentFilterFinishReasonError) as exc:
            logger.warning("LLM response for %s was cut off: %s", schema_name, type(exc).__name__)
            raise LLMResponseError("The language model returned an incomplete response.") from exc
        except ValidationError as exc:
            logger.warning("LLM response for %s failed validation: %s", schema_name, exc)
            raise LLMResponseError(
                "The language model response did not match the expected schema."
            ) from exc
        except openai.APIStatusError as exc:
            logger.error("LLM request for %s failed with HTTP %d", schema_name, exc.status_code)
            raise LLMUnavailableError("The language model service rejected the request.") from exc
        except openai.APIError as exc:
            logger.error("LLM request for %s failed: %s", schema_name, type(exc).__name__)
            raise LLMUnavailableError("The language model service could not be reached.") from exc

        if completion.usage is not None:
            logger.info(
                "LLM call model=%s schema=%s prompt_tokens=%d completion_tokens=%d",
                completion.model,
                schema_name,
                completion.usage.prompt_tokens,
                completion.usage.completion_tokens,
            )

        message = completion.choices[0].message
        if message.refusal:
            logger.warning("LLM refused %s request", schema_name)
            raise LLMResponseError("The language model declined to process the document.")
        if message.parsed is None:
            raise LLMResponseError("The language model returned no structured output.")
        return message.parsed

    async def aclose(self) -> None:
        await self._client.close()


def create_llm_client(settings: Settings) -> OpenAILLMClient | None:
    """Build the configured client, or ``None`` when no API key is set."""
    if settings.openai_api_key is None or not settings.llm_configured:
        return None
    client = AsyncOpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        timeout=settings.openai_timeout_seconds,
        max_retries=settings.openai_max_retries,
    )
    return OpenAILLMClient(
        client, model=settings.openai_model, temperature=settings.openai_temperature
    )
