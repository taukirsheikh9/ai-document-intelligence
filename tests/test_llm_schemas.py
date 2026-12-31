from datetime import date
from decimal import Decimal
from typing import Any

import pytest
from pydantic import BaseModel, Field

from app.extraction.llm_schemas import llm_schema_for, to_document_data
from app.schemas.common import FieldStatus, SourceLocation, StrictModel
from app.schemas.documents import (
    DOCUMENT_SCHEMAS,
    ContractData,
    InvoiceData,
    ReceiptData,
)
from tests.fakes import absent, found, llm_answer


def _walk(schema: Any) -> list[dict[str, Any]]:
    """Return every JSON-schema object definition in ``schema``."""
    objects: list[dict[str, Any]] = []
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            objects.append(schema)
        for value in schema.values():
            objects.extend(_walk(value))
    elif isinstance(schema, list):
        for value in schema:
            objects.extend(_walk(value))
    return objects


def _contains_key(schema: Any, key: str) -> bool:
    if isinstance(schema, dict):
        return key in schema or any(_contains_key(v, key) for v in schema.values())
    if isinstance(schema, list):
        return any(_contains_key(v, key) for v in schema)
    return False


@pytest.mark.parametrize("api_model", DOCUMENT_SCHEMAS.values(), ids=lambda m: m.__name__)
def test_llm_schemas_satisfy_strict_structured_output_rules(api_model: type[BaseModel]) -> None:
    schema = llm_schema_for(api_model).model_json_schema()

    for obj in _walk(schema):
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == set(obj["properties"])
    assert not _contains_key(schema, "default")
    assert "document_type" not in schema["properties"]


def test_llm_schema_is_cached_and_carries_descriptions() -> None:
    schema = llm_schema_for(InvoiceData)

    assert llm_schema_for(InvoiceData) is schema
    assert schema.model_fields["total_amount"].description == "Total including tax."


@pytest.mark.parametrize("api_model", DOCUMENT_SCHEMAS.values(), ids=lambda m: m.__name__)
def test_blank_answer_converts_to_all_missing(api_model: type[BaseModel]) -> None:
    data = to_document_data(llm_answer(api_model), api_model, page_count=1)

    assert data == api_model.model_validate(
        {
            name: _all_missing(value)
            for name, value in api_model().model_dump().items()
            if name != "document_type"
        }
    )


def _all_missing(value: Any) -> Any:
    if isinstance(value, dict) and "status" in value:
        return {**value, "confidence": 0.9}
    if isinstance(value, dict):
        return {k: _all_missing(v) for k, v in value.items()}
    return value


def test_values_are_typed_and_sourced() -> None:
    answer = llm_answer(
        InvoiceData,
        invoice_number=found("INV-9", page=2, evidence="Invoice no. INV-9"),
        invoice_date=found("2024-03-15"),
        total_amount=found("1190.50"),
        currency=found(" eur "),
        vendor={"name": found("ACME GmbH")},
        line_items=[
            {
                "description": found("Widget"),
                "quantity": found("2"),
                "unit_price": found("10.00"),
                "amount": found("20.00"),
            }
        ],
    )

    data = to_document_data(answer, InvoiceData, page_count=2)

    assert data.invoice_number.value == "INV-9"
    assert data.invoice_number.status is FieldStatus.EXTRACTED
    assert data.invoice_number.source == SourceLocation(page=2, text_snippet="Invoice no. INV-9")
    assert data.invoice_date.value == date(2024, 3, 15)
    assert data.total_amount.value == Decimal("1190.50")
    assert data.currency.value == "EUR"
    assert data.vendor.name.value == "ACME GmbH"
    assert data.line_items[0].amount.value == Decimal("20.00")


def test_boolean_fields() -> None:
    answer = llm_answer(ContractData, auto_renewal=found(True, evidence="renews automatically"))

    assert to_document_data(answer, ContractData, page_count=1).auto_renewal.value is True


def test_missing_status_discards_any_value() -> None:
    answer = llm_answer(InvoiceData, due_date=found("2024-04-15", status="missing"))

    field = to_document_data(answer, InvoiceData, page_count=1).due_date

    assert field.status is FieldStatus.MISSING
    assert field.value is None
    assert field.source is None


def test_extracted_without_value_is_downgraded() -> None:
    answer = llm_answer(InvoiceData, due_date=found(None, evidence="Due: ___"))

    field = to_document_data(answer, InvoiceData, page_count=1).due_date

    assert field.status is FieldStatus.UNCERTAIN
    assert field.value is None
    assert field.note == "Reported as extracted but no value was returned."


def test_citation_of_nonexistent_page_is_downgraded() -> None:
    answer = llm_answer(InvoiceData, invoice_number=found("INV-1", page=5))

    field = to_document_data(answer, InvoiceData, page_count=2).invoice_number

    assert field.status is FieldStatus.UNCERTAIN
    assert field.value == "INV-1"
    assert field.source is None
    assert field.note == "Cited page 5 does not exist in the document."


@pytest.mark.parametrize(
    ("field_name", "raw"),
    [("invoice_date", "15/03/2024"), ("total_amount", "1.190,00"), ("currency", "\u20ac")],
)
def test_unparseable_values_become_uncertain(field_name: str, raw: str) -> None:
    answer = llm_answer(InvoiceData, **{field_name: found(raw, page=1)})

    field = getattr(to_document_data(answer, InvoiceData, page_count=1), field_name)

    assert field.status is FieldStatus.UNCERTAIN
    assert field.value is None
    assert field.source is not None
    assert raw in field.note


def test_uncertain_values_are_kept_with_note() -> None:
    answer = llm_answer(
        ReceiptData,
        total_amount=found("12.50", status="uncertain", confidence=0.4, note="Smudged digit."),
    )

    field = to_document_data(answer, ReceiptData, page_count=1).total_amount

    assert field.status is FieldStatus.UNCERTAIN
    assert field.value == Decimal("12.50")
    assert field.confidence == 0.4
    assert field.note == "Smudged digit."


def test_blank_strings_count_as_no_value() -> None:
    answer = llm_answer(InvoiceData, invoice_number=found("   ", evidence="Invoice no."))

    field = to_document_data(answer, InvoiceData, page_count=1).invoice_number

    assert field.status is FieldStatus.UNCERTAIN
    assert field.value is None


def test_long_evidence_is_clipped_to_schema_limit() -> None:
    answer = llm_answer(InvoiceData, invoice_number=found("INV-1", evidence="x" * 2000))

    field = to_document_data(answer, InvoiceData, page_count=1).invoice_number

    assert field.source is not None
    assert len(field.source.text_snippet or "") == 500


def test_unsupported_schema_field_types_are_rejected() -> None:
    class BadSchema(StrictModel):
        count: int = Field(default=0)

    with pytest.raises(TypeError, match="Unsupported field annotation"):
        llm_schema_for(BadSchema)


def test_absent_helper_matches_missing_contract() -> None:
    answer = llm_answer(InvoiceData, invoice_number=absent(confidence=0.7))

    field = to_document_data(answer, InvoiceData, page_count=1).invoice_number

    assert field.status is FieldStatus.MISSING
    assert field.confidence == 0.7
