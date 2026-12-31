"""End-to-end flows through the HTTP API with a fake LLM: upload -> background processing ->
status -> listing -> deletion, for every supported document type."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.classification.classifier import LLMClassification
from app.core.config import Settings
from app.extraction.llm_schemas import llm_schema_for
from app.main import create_app
from app.schemas.documents import ContractData, InvoiceData, PurchaseOrderData, ReceiptData
from app.schemas.enums import DocumentType
from tests.fakes import FakeLLMClient, absent, found, llm_answer
from tests.sample_documents import make_pdf

DOCUMENTS_URL = "/api/v1/documents"


def _line(description: str, quantity: str, unit_price: str, amount: str) -> dict[str, Any]:
    return {
        "description": found(description),
        "quantity": found(quantity),
        "unit_price": found(unit_price),
        "amount": found(amount),
    }


def _party(name: str, role: str) -> dict[str, Any]:
    return {"name": found(name), "role": found(role), "address": absent()}


@dataclass(frozen=True)
class Scenario:
    document_type: DocumentType
    model: type[BaseModel]
    text: str
    answer: dict[str, Any]
    expected: dict[str, Any]
    """Dotted extraction path -> expected JSON value."""


SCENARIOS = [
    Scenario(
        DocumentType.INVOICE,
        InvoiceData,
        "INVOICE INV-7\nACME GmbH\n4 x Widget 50.00\nNet 200.00 VAT 38.00 Total 238.00 EUR",
        {
            "invoice_number": found("INV-7"),
            "invoice_date": found("2024-05-02"),
            "due_date": found("2024-06-01"),
            "vendor": {"name": found("ACME GmbH")},
            "currency": found("EUR"),
            "subtotal": found("200.00"),
            "tax_amount": found("38.00"),
            "total_amount": found("238.00"),
            "line_items": [_line("Widget", "4", "50.00", "200.00")],
        },
        {"invoice_number": "INV-7", "vendor.name": "ACME GmbH", "total_amount": "238.00"},
    ),
    Scenario(
        DocumentType.RECEIPT,
        ReceiptData,
        "Corner Cafe\n2024-05-02\nSubtotal 10.00 Tax 0.80 Tip 2.00 Total 12.80 USD",
        {
            "transaction_date": found("2024-05-02"),
            "merchant": {"name": found("Corner Cafe")},
            "currency": found("USD"),
            "subtotal": found("10.00"),
            "tax_amount": found("0.80"),
            "tip_amount": found("2.00"),
            "total_amount": found("12.80"),
        },
        {"merchant.name": "Corner Cafe", "tip_amount": "2.00", "total_amount": "12.80"},
    ),
    Scenario(
        DocumentType.PURCHASE_ORDER,
        PurchaseOrderData,
        "PURCHASE ORDER PO-1001\nBuyer Ltd -> Supplier AG\n10 x Bolt 50.00\nTotal 595.00 EUR",
        {
            "po_number": found("PO-1001"),
            "order_date": found("2024-05-01"),
            "delivery_date": found("2024-05-20"),
            "buyer": {"name": found("Buyer Ltd")},
            "supplier": {"name": found("Supplier AG")},
            "currency": found("EUR"),
            "subtotal": found("500.00"),
            "tax_amount": found("95.00"),
            "total_amount": found("595.00"),
            "line_items": [_line("Bolt", "10", "50.00", "500.00")],
        },
        {"po_number": "PO-1001", "delivery_date": "2024-05-20", "line_items.0.quantity": "10"},
    ),
    Scenario(
        DocumentType.CONTRACT,
        ContractData,
        "MASTER SERVICES AGREEMENT between A Corp and B Corp, effective 2024-01-01",
        {
            "title": found("Master Services Agreement"),
            "effective_date": found("2024-01-01"),
            "expiration_date": found("2025-12-31"),
            "parties": [_party("A Corp", "client"), _party("B Corp", "provider")],
            "auto_renewal": found(True),
            "contract_value": found("120000.00"),
            "currency": found("EUR"),
        },
        {"title": "Master Services Agreement", "parties.1.role": "provider", "auto_renewal": True},
    ),
]


@contextmanager
def _client_for(settings: Settings, scenario: Scenario, **answer: Any) -> Iterator[TestClient]:
    llm = FakeLLMClient(
        {
            LLMClassification: LLMClassification(
                rationale="Matches the layout.",
                document_type=scenario.document_type,
                confidence=0.95,
            ),
            llm_schema_for(scenario.model): llm_answer(
                scenario.model, **{**scenario.answer, **answer}
            ),
        }
    )
    with TestClient(create_app(settings, llm_client=llm)) as client:
        yield client


def _value(extraction: dict[str, Any], path: str) -> Any:
    node: Any = extraction
    for key in path.split("."):
        node = node[int(key)] if isinstance(node, list) else node[key]
    return node["value"]


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.document_type.value)
def test_full_lifecycle(settings: Settings, scenario: Scenario) -> None:
    with _client_for(settings, scenario) as client:
        upload = client.post(
            DOCUMENTS_URL,
            files={"file": ("document.pdf", make_pdf(scenario.text), "application/pdf")},
        )
        assert upload.status_code == 202
        assert upload.json()["status"] == "pending"

        result = client.get(upload.headers["Location"]).json()

        assert result["status"] == "completed"
        assert result["classification"]["document_type"] == scenario.document_type
        extraction = result["extraction"]
        assert extraction["document_type"] == scenario.document_type
        for path, expected in scenario.expected.items():
            assert _value(extraction, path) == expected, path
        assert result["validation_issues"] == []
        assert result["confidence"] == 0.95
        assert result["needs_review"] is False

        listing = client.get(DOCUMENTS_URL, params={"document_type": scenario.document_type})
        assert [item["document_id"] for item in listing.json()["items"]] == [result["document_id"]]

        document_url = f"{DOCUMENTS_URL}/{result['document_id']}"
        assert client.delete(document_url).status_code == 204
        assert client.get(document_url).status_code == 404


def test_inconsistent_invoice_is_flagged_for_review(settings: Settings) -> None:
    with _client_for(settings, SCENARIOS[0], total_amount=found("283.00")) as client:
        result = client.post(
            DOCUMENTS_URL,
            files={"file": ("invoice.pdf", make_pdf(SCENARIOS[0].text), "application/pdf")},
            params={"wait": "true"},
        ).json()

        assert result["status"] == "completed"
        assert [(i["code"], i["severity"], i["field"]) for i in result["validation_issues"]] == [
            ("total_mismatch", "error", "total_amount")
        ]
        assert result["needs_review"] is True
        listing = client.get(DOCUMENTS_URL, params={"needs_review": "true"}).json()
        assert listing["total"] == 1
