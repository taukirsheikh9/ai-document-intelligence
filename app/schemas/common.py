"""Generic building blocks for extracted data: field status, provenance and confidence."""

from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Generic, Self, TypeVar

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)


class StrictModel(BaseModel):
    """Base model that rejects unknown keys (e.g. hallucinated fields from an LLM)."""

    model_config = ConfigDict(extra="forbid")


class FieldStatus(StrEnum):
    EXTRACTED = "extracted"
    """Value found in the document with sufficient confidence."""
    MISSING = "missing"
    """Value not present in the document."""
    UNCERTAIN = "uncertain"
    """Value may be present but is ambiguous, illegible or low-confidence; needs review."""


class BoundingBox(StrictModel):
    """Rectangle in PDF page coordinates (points, origin top-left)."""

    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode="after")
    def _check_ordering(self) -> Self:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("bounding box must satisfy x0 <= x1 and y0 <= y1")
        return self


class SourceLocation(StrictModel):
    """Where in the source document a value was found."""

    page: int = Field(ge=1, description="1-based page number.")
    text_snippet: str | None = Field(
        default=None, max_length=500, description="Verbatim text the value was read from."
    )
    bbox: BoundingBox | None = None


T = TypeVar("T")


class ExtractedField(StrictModel, Generic[T]):
    """A single extracted value together with its status, confidence and provenance.

    Invariants:
    - ``missing``: ``value`` and ``source`` must be null.
    - ``extracted``: ``value`` must be set.
    - ``uncertain``: ``value`` may be null (e.g. illegible) or a best-effort reading.
    """

    value: T | None = None
    status: FieldStatus = FieldStatus.MISSING
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    source: SourceLocation | None = None
    note: str | None = Field(
        default=None, max_length=500, description="Reason for uncertainty or reviewer note."
    )

    @model_validator(mode="after")
    def _check_status_consistency(self) -> Self:
        if self.status is FieldStatus.MISSING:
            if self.value is not None:
                raise ValueError("a missing field must not have a value")
            if self.source is not None:
                raise ValueError("a missing field must not have a source location")
        elif self.status is FieldStatus.EXTRACTED and self.value is None:
            raise ValueError("an extracted field must have a value")
        return self

    @classmethod
    def missing(cls, note: str | None = None) -> Self:
        return cls(status=FieldStatus.MISSING, note=note)

    @classmethod
    def extracted(
        cls,
        value: T,
        *,
        confidence: float | None = None,
        source: SourceLocation | None = None,
    ) -> Self:
        return cls(
            value=value, status=FieldStatus.EXTRACTED, confidence=confidence, source=source
        )

    @classmethod
    def uncertain(
        cls,
        value: T | None = None,
        *,
        confidence: float | None = None,
        source: SourceLocation | None = None,
        note: str | None = None,
    ) -> Self:
        return cls(
            value=value,
            status=FieldStatus.UNCERTAIN,
            confidence=confidence,
            source=source,
            note=note,
        )


def _normalize_currency(value: object) -> object:
    # Runs before the pattern check, which pydantic applies ahead of ``to_upper``.
    return value.strip().upper() if isinstance(value, str) else value


CurrencyCode = Annotated[
    str, BeforeValidator(_normalize_currency), StringConstraints(pattern=r"^[A-Z]{3}$")
]
"""ISO 4217 alphabetic currency code, e.g. ``EUR``."""

StrField = ExtractedField[str]
DateField = ExtractedField[date]
DecimalField = ExtractedField[Decimal]
CurrencyField = ExtractedField[CurrencyCode]
BoolField = ExtractedField[bool]
