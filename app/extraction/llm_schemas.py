"""LLM-facing mirrors of the extraction schemas, and conversion of LLM answers back to them.

The API schemas in :mod:`app.schemas.documents` are designed for clients: typed values (dates,
decimals), defaults and invariants. OpenAI strict structured outputs need a different shape:
every property required, no defaults, ``null`` instead of optional. The LLM schema is derived
from the API schema, so adding a document type only requires defining its API schema.

Each field asks the model for verbatim ``evidence`` and a ``page`` before the ``value``, to
ground answers in the document. Values are requested as strings and parsed by the API models;
a value that cannot be parsed becomes ``uncertain`` (raw text kept in the note) instead of
failing the whole document.
"""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from functools import cache
from typing import Any, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from app.schemas.common import CurrencyCode, ExtractedField, FieldStatus, SourceLocation

_SKIPPED_FIELDS = frozenset({"document_type"})
_MAX_TEXT_CHARS = 500


class LLMModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True, slots=True)
class _ValueSpec:
    model_name: str
    llm_type: type
    description: str


_VALUE_SPECS: tuple[tuple[object, _ValueSpec], ...] = (
    (str, _ValueSpec("TextValue", str, "The value as written in the document.")),
    (date, _ValueSpec("DateValue", str, "Date in ISO 8601 format YYYY-MM-DD.")),
    (
        Decimal,
        _ValueSpec(
            "AmountValue",
            str,
            "Plain number with '.' as decimal separator and no thousands separators or "
            "currency symbols, e.g. 1190.00 or -25.5.",
        ),
    ),
    (CurrencyCode, _ValueSpec("CurrencyValue", str, "ISO 4217 currency code, e.g. EUR.")),
    (bool, _ValueSpec("BooleanValue", bool, "true or false.")),
)


def _value_spec(value_type: object) -> _ValueSpec:
    for candidate, spec in _VALUE_SPECS:
        if candidate == value_type:
            return spec
    raise TypeError(f"Unsupported extracted value type: {value_type!r}")


def _extracted_value_type(annotation: object) -> object | None:
    """Return ``T`` for ``ExtractedField[T]`` annotations, otherwise ``None``."""
    if isinstance(annotation, type) and issubclass(annotation, ExtractedField):
        args = annotation.__pydantic_generic_metadata__["args"]
        if len(args) != 1:
            raise TypeError(f"{annotation!r} must be parametrised, e.g. ExtractedField[str]")
        return args[0]
    return None


@cache
def _llm_field_model(spec: _ValueSpec) -> type[LLMModel]:
    return create_model(
        spec.model_name,
        __base__=LLMModel,
        evidence=(
            str | None,
            Field(description="Verbatim document text the value was read from, or null."),
        ),
        page=(int | None, Field(description="1-based page number of the evidence, or null.")),
        value=(spec.llm_type | None, Field(description=f"{spec.description} Null if absent.")),
        status=(
            FieldStatus,
            Field(
                description="extracted: clearly present and legible; uncertain: present but "
                "ambiguous, partly illegible or needing interpretation; missing: not in the "
                "document."
            ),
        ),
        confidence=(
            float,
            Field(ge=0.0, le=1.0, description="Probability (0-1) that the value is correct."),
        ),
        note=(str | None, Field(description="Why the value is uncertain, otherwise null.")),
    )


def _llm_annotation(annotation: Any) -> Any:
    if (value_type := _extracted_value_type(annotation)) is not None:
        return _llm_field_model(_value_spec(value_type))
    if get_origin(annotation) is list:
        (item,) = get_args(annotation)
        return list[_llm_annotation(item)]
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return llm_schema_for(annotation)
    raise TypeError(f"Unsupported field annotation in extraction schema: {annotation!r}")


@cache
def llm_schema_for(api_model: type[BaseModel]) -> type[LLMModel]:
    """Derive the strict-mode LLM response schema for an extraction schema (cached)."""
    fields: dict[str, Any] = {
        name: (_llm_annotation(info.annotation), Field(description=info.description))
        for name, info in api_model.model_fields.items()
        if name not in _SKIPPED_FIELDS
    }
    return create_model(api_model.__name__, __base__=LLMModel, **fields)


def to_document_data[M: BaseModel](answer: BaseModel, api_model: type[M], *, page_count: int) -> M:
    """Convert an LLM answer (an instance of ``llm_schema_for(api_model)``) to ``api_model``."""
    return api_model.model_validate(_convert_model(answer, api_model, page_count))


def _convert_model(
    answer: BaseModel, api_model: type[BaseModel], page_count: int
) -> dict[str, Any]:
    return {
        name: _convert(getattr(answer, name), info.annotation, page_count)
        for name, info in api_model.model_fields.items()
        if name not in _SKIPPED_FIELDS
    }


def _convert(answer: Any, annotation: Any, page_count: int) -> Any:
    if _extracted_value_type(annotation) is not None:
        return _convert_field(answer, annotation, page_count)
    if get_origin(annotation) is list:
        (item,) = get_args(annotation)
        return [_convert(entry, item, page_count) for entry in answer]
    return _convert_model(answer, annotation, page_count)


def _clip(text: str | None) -> str | None:
    text = text.strip() if text else None
    return text[:_MAX_TEXT_CHARS] if text else None


def _convert_field(
    answer: Any, field_type: type[ExtractedField[Any]], page_count: int
) -> ExtractedField[Any]:
    """Map one LLM field answer to an ``ExtractedField``, applying anti-hallucination rules:

    - ``missing`` always discards any value: a value the model itself says is absent is
      treated as invented.
    - ``extracted`` without a value, a citation of a non-existent page, or a value that does
      not parse are downgraded to ``uncertain`` for review.
    """
    value = (answer.value.strip() or None) if isinstance(answer.value, str) else answer.value
    status: FieldStatus = answer.status
    note = _clip(answer.note)

    if status is FieldStatus.MISSING:
        return field_type(status=FieldStatus.MISSING, confidence=answer.confidence, note=note)

    source = None
    if answer.page is not None:
        if 1 <= answer.page <= page_count:
            source = SourceLocation(page=answer.page, text_snippet=_clip(answer.evidence))
        else:
            status = FieldStatus.UNCERTAIN
            note = f"Cited page {answer.page} does not exist in the document."
    if value is None and status is FieldStatus.EXTRACTED:
        status = FieldStatus.UNCERTAIN
        note = note or "Reported as extracted but no value was returned."

    try:
        return field_type.model_validate(
            {
                "value": value,
                "status": status,
                "confidence": answer.confidence,
                "source": source,
                "note": note,
            }
        )
    except ValidationError:
        return field_type(
            status=FieldStatus.UNCERTAIN,
            confidence=answer.confidence,
            source=source,
            note=_clip(f"Could not interpret value {value!r}."),
        )
