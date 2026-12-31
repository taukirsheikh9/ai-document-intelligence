from datetime import date
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from app.schemas.common import FieldStatus
from app.schemas.documents import InvoiceData
from app.schemas.enums import DocumentType


def _extracted(value: Any, page: int = 1) -> dict[str, Any]:
    return {"value": value, "status": "extracted", "confidence": 0.95, "source": {"page": page}}


@pytest.fixture
def invoice_payload() -> dict[str, Any]:
    return {
        "document_type": "invoice",
        "invoice_number": _extracted("INV-2024-001"),
        "invoice_date": _extracted("2024-03-15"),
        "due_date": {"status": "missing"},
        "vendor": {"name": _extracted("Acme GmbH"), "tax_id": _extracted("DE123456789")},
        "customer": {"name": _extracted("Globex Ltd")},
        "currency": _extracted("eur"),
        "subtotal": _extracted("1000.00"),
        "tax_amount": _extracted("190.00"),
        "total_amount": {
            "value": "1190.00",
            "status": "uncertain",
            "confidence": 0.5,
            "source": {"page": 2},
            "note": "Total partially obscured by stamp",
        },
        "line_items": [
            {
                "description": _extracted("Consulting services"),
                "quantity": _extracted("10"),
                "unit_price": _extracted("100.00"),
                "amount": _extracted("1000.00"),
            }
        ],
    }


def test_empty_invoice_has_all_fields_missing() -> None:
    invoice = InvoiceData()

    assert invoice.document_type is DocumentType.INVOICE
    assert invoice.invoice_number.status is FieldStatus.MISSING
    assert invoice.vendor.name.status is FieldStatus.MISSING
    assert invoice.total_amount.value is None
    assert invoice.line_items == []


def test_valid_invoice_payload_is_parsed(invoice_payload: dict[str, Any]) -> None:
    invoice = InvoiceData.model_validate(invoice_payload)

    assert invoice.invoice_number.value == "INV-2024-001"
    assert invoice.invoice_date.value == date(2024, 3, 15)
    assert invoice.currency.value == "EUR"
    assert invoice.subtotal.value == Decimal("1000.00")
    assert invoice.line_items[0].quantity.value == Decimal("10")


def test_distinguishes_extracted_missing_and_uncertain(invoice_payload: dict[str, Any]) -> None:
    invoice = InvoiceData.model_validate(invoice_payload)

    assert invoice.invoice_number.status is FieldStatus.EXTRACTED
    assert invoice.due_date.status is FieldStatus.MISSING
    assert invoice.total_amount.status is FieldStatus.UNCERTAIN
    assert invoice.total_amount.note == "Total partially obscured by stamp"
    # Omitted fields default to missing rather than being invented.
    assert invoice.payment_terms.status is FieldStatus.MISSING
    assert invoice.customer.tax_id.status is FieldStatus.MISSING


def test_rejects_hallucinated_top_level_field(invoice_payload: dict[str, Any]) -> None:
    invoice_payload["bank_iban"] = _extracted("DE00 0000")

    with pytest.raises(ValidationError, match="bank_iban"):
        InvoiceData.model_validate(invoice_payload)


def test_rejects_wrong_document_type(invoice_payload: dict[str, Any]) -> None:
    invoice_payload["document_type"] = "receipt"

    with pytest.raises(ValidationError):
        InvoiceData.model_validate(invoice_payload)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [("invoice_date", _extracted("31/31/2024")), ("currency", _extracted("Euro")),
     ("subtotal", _extracted("a lot")), ("due_date", {"status": "missing", "value": "2024-04-01"})],
)
def test_rejects_invalid_field_values(
    invoice_payload: dict[str, Any], field: str, bad_value: dict[str, Any]
) -> None:
    invoice_payload[field] = bad_value

    with pytest.raises(ValidationError):
        InvoiceData.model_validate(invoice_payload)


def test_json_serialisation_keeps_decimal_precision(invoice_payload: dict[str, Any]) -> None:
    dumped = InvoiceData.model_validate(invoice_payload).model_dump(mode="json")

    assert dumped["subtotal"]["value"] == "1000.00"
    assert dumped["invoice_date"]["value"] == "2024-03-15"
