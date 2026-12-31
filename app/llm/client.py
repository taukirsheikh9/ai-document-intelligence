"""Provider-neutral interface for structured (schema-constrained) LLM calls."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel

from app.core.errors import LLMNotConfiguredError

ImageDetail = Literal["low", "high", "auto"]


@dataclass(frozen=True, slots=True)
class TextPart:
    text: str


@dataclass(frozen=True, slots=True)
class ImagePart:
    data: bytes = field(repr=False)
    media_type: str = "image/png"
    detail: ImageDetail = "auto"


type ContentPart = TextPart | ImagePart


class LLMClient(Protocol):
    async def generate_structured[T: BaseModel](
        self,
        *,
        instructions: str,
        content: Sequence[ContentPart],
        response_model: type[T],
    ) -> T:
        """Return the model's answer parsed and validated as ``response_model``.

        Raises:
            LLMUnavailableError: the provider could not be reached or rejected the request.
            LLMResponseError: the answer was refused, truncated or did not match the schema.
        """
        ...


class UnconfiguredLLMClient:
    """Stand-in used when no provider is configured: every call fails with a clear error."""

    async def generate_structured[T: BaseModel](
        self,
        *,
        instructions: str,
        content: Sequence[ContentPart],
        response_model: type[T],
    ) -> T:
        raise LLMNotConfiguredError("No language model is configured on the server.")
