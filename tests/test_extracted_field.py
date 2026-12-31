from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.schemas.common import (
    BoundingBox,
    CurrencyField,
    DateField,
    DecimalField,
    FieldStatus,
    SourceLocation,
    StrField,
)


def test_default_is_missing() -> None:
    field = StrField()

    assert field.status is FieldStatus.MISSING
    assert field.value is None
    assert field.source is None


def test_extracted_factory_keeps_provenance() -> None:
    source = SourceLocation(page=2, text_snippet="Invoice No: INV-001")

    field = StrField.extracted("INV-001", confidence=0.95, source=source)

    assert field.status is FieldStatus.EXTRACTED
    assert field.value == "INV-001"
    assert field.source is not None
    assert field.source.page == 2


def test_extracted_requires_value() -> None:
    with pytest.raises(ValidationError, match="must have a value"):
        StrField(status=FieldStatus.EXTRACTED, value=None)


def test_missing_rejects_value() -> None:
    with pytest.raises(ValidationError, match="must not have a value"):
        StrField(status=FieldStatus.MISSING, value="hallucinated")


def test_missing_rejects_source() -> None:
    with pytest.raises(ValidationError, match="must not have a source"):
        StrField(status=FieldStatus.MISSING, source=SourceLocation(page=1))


@pytest.mark.parametrize("value", [None, "maybe INV-001"])
def test_uncertain_allows_value_or_none(value: str | None) -> None:
    field = StrField.uncertain(value, confidence=0.4, note="Partially illegible")

    assert field.status is FieldStatus.UNCERTAIN
    assert field.value == value
    assert field.note == "Partially illegible"


@pytest.mark.parametrize("confidence", [-0.01, 1.01])
def test_confidence_must_be_between_0_and_1(confidence: float) -> None:
    with pytest.raises(ValidationError):
        StrField.extracted("x", confidence=confidence)


def test_page_numbers_are_one_based() -> None:
    with pytest.raises(ValidationError):
        SourceLocation(page=0)


def test_bounding_box_must_be_ordered() -> None:
    with pytest.raises(ValidationError):
        BoundingBox(x0=10, y0=10, x1=5, y1=20)


def test_unknown_keys_are_rejected() -> None:
    with pytest.raises(ValidationError):
        StrField.model_validate({"value": "x", "status": "extracted", "made_up": True})


def test_value_types_are_validated() -> None:
    assert DateField.extracted("2024-03-15").value == date(2024, 3, 15)
    assert DecimalField.extracted("1234.50").value == Decimal("1234.50")

    with pytest.raises(ValidationError):
        DateField.extracted("not a date")
    with pytest.raises(ValidationError):
        DecimalField.extracted("twelve")


def test_currency_is_normalised_and_validated() -> None:
    assert CurrencyField.extracted(" eur ").value == "EUR"

    for invalid in ("EURO", "€", "E1"):
        with pytest.raises(ValidationError):
            CurrencyField.extracted(invalid)


def test_json_round_trip() -> None:
    field = DecimalField.extracted(
        Decimal("99.99"), confidence=0.9, source=SourceLocation(page=1, text_snippet="99.99")
    )

    restored = DecimalField.model_validate_json(field.model_dump_json())

    assert restored == field
