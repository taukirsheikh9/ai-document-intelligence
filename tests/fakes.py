"""Test doubles for external services."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast, get_origin

from pydantic import BaseModel

from app.extraction.llm_schemas import llm_schema_for
from app.llm.client import ContentPart, ImagePart, TextPart


@dataclass(frozen=True)
class LLMCall:
    instructions: str
    content: list[ContentPart]
    response_model: type[BaseModel]

    @property
    def text(self) -> str:
        return "\n".join(part.text for part in self.content if isinstance(part, TextPart))

    @property
    def images(self) -> list[ImagePart]:
        return [part for part in self.content if isinstance(part, ImagePart)]


class FakeLLMClient:
    """Returns a canned answer (or raises a canned error) per response schema and records
    every call. Requesting an unconfigured schema fails the test loudly."""

    def __init__(self, responses: Mapping[type[BaseModel], BaseModel | Exception]) -> None:
        self.responses = dict(responses)
        self.calls: list[LLMCall] = []

    async def generate_structured[T: BaseModel](
        self,
        *,
        instructions: str,
        content: Sequence[ContentPart],
        response_model: type[T],
    ) -> T:
        self.calls.append(LLMCall(instructions, list(content), response_model))
        outcome = self.responses[response_model]
        if isinstance(outcome, Exception):
            raise outcome
        return cast(T, outcome)


def found(
    value: Any,
    *,
    page: int | None = 1,
    evidence: str | None = None,
    status: str = "extracted",
    confidence: float = 0.95,
    note: str | None = None,
) -> dict[str, Any]:
    """An LLM field answer for a value present in the document."""
    return {
        "evidence": evidence if evidence is not None else str(value),
        "page": page,
        "value": value,
        "status": status,
        "confidence": confidence,
        "note": note,
    }


def absent(confidence: float = 0.9) -> dict[str, Any]:
    """An LLM field answer for a value not present in the document."""
    return {
        "evidence": None,
        "page": None,
        "value": None,
        "status": "missing",
        "confidence": confidence,
        "note": None,
    }


def _is_field_model(model: type[BaseModel]) -> bool:
    return "evidence" in model.model_fields


def _blank(schema: type[BaseModel]) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for name, info in schema.model_fields.items():
        annotation = info.annotation
        if get_origin(annotation) is list:
            data[name] = []
        elif isinstance(annotation, type) and _is_field_model(annotation):
            data[name] = absent()
        else:
            data[name] = _blank(cast(type[BaseModel], annotation))
    return data


def llm_answer(api_model: type[BaseModel], **overrides: Any) -> BaseModel:
    """Build a valid LLM answer for ``api_model``: every field ``missing`` except overrides.
    Overrides for nested objects (e.g. ``vendor={"name": found("ACME")}``) are merged."""
    schema = llm_schema_for(api_model)
    data = _blank(schema)
    for name, value in overrides.items():
        current = data[name]
        is_nested = isinstance(current, dict) and "status" not in current
        data[name] = {**current, **value} if is_nested else value
    return schema.model_validate(data)
