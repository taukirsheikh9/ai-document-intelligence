from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from app.schemas.classification import ClassificationResult
from app.schemas.documents import (
    DOCUMENT_SCHEMAS,
    SUPPORTED_DOCUMENT_TYPES,
    ContractData,
    ExtractionData,
    InvoiceData,
    PurchaseOrderData,
    ReceiptData,
)
from app.schemas.enums import DocumentType, ProcessingStatus
from app.schemas.errors import ErrorDetail
from app.schemas.processing import DocumentMetadata, DocumentProcessingResult

_extraction_adapter: TypeAdapter[Any] = TypeAdapter(ExtractionData)


def test_registry_covers_every_supported_type() -> None:
    assert set(DocumentType) - SUPPORTED_DOCUMENT_TYPES == {DocumentType.UNKNOWN}
    for document_type, schema in DOCUMENT_SCHEMAS.items():
        assert schema().document_type is document_type


@pytest.mark.parametrize(
    ("document_type", "expected_cls"),
    [
        ("invoice", InvoiceData),
        ("receipt", ReceiptData),
        ("purchase_order", PurchaseOrderData),
        ("contract", ContractData),
    ],
)
def test_union_dispatches_on_document_type(document_type: str, expected_cls: type) -> None:
    parsed = _extraction_adapter.validate_python({"document_type": document_type})

    assert isinstance(parsed, expected_cls)


@pytest.mark.parametrize("document_type", ["unknown", "bank_statement", None])
def test_union_rejects_unsupported_types(document_type: str | None) -> None:
    with pytest.raises(ValidationError):
        _extraction_adapter.validate_python({"document_type": document_type})


def test_contract_parties_and_boolean_fields() -> None:
    contract = ContractData.model_validate(
        {
            "parties": [
                {"name": {"value": "Acme", "status": "extracted"},
                 "role": {"value": "supplier", "status": "extracted"}}
            ],
            "auto_renewal": {"value": True, "status": "extracted"},
        }
    )

    assert contract.parties[0].role.value == "supplier"
    assert contract.auto_renewal.value is True


def _metadata() -> DocumentMetadata:
    return DocumentMetadata(filename="invoice.pdf", content_type="application/pdf", size_bytes=1024)


def test_completed_result_with_matching_types() -> None:
    result = DocumentProcessingResult(
        document_id=uuid4(),
        status=ProcessingStatus.COMPLETED,
        metadata=_metadata(),
        classification=ClassificationResult(document_type=DocumentType.INVOICE, confidence=0.9),
        extraction=InvoiceData(),
        created_at=datetime.now(UTC),
    )

    assert isinstance(result.extraction, InvoiceData)


def test_result_rejects_mismatched_extraction_type() -> None:
    with pytest.raises(ValidationError, match="does not match"):
        DocumentProcessingResult(
            document_id=uuid4(),
            status=ProcessingStatus.COMPLETED,
            metadata=_metadata(),
            classification=ClassificationResult(
                document_type=DocumentType.RECEIPT, confidence=0.9
            ),
            extraction=InvoiceData(),
            created_at=datetime.now(UTC),
        )


def test_failed_result_requires_error() -> None:
    with pytest.raises(ValidationError, match="must include an error"):
        DocumentProcessingResult(
            document_id=uuid4(),
            status=ProcessingStatus.FAILED,
            metadata=_metadata(),
            created_at=datetime.now(UTC),
        )


def test_error_only_allowed_on_failed_result() -> None:
    with pytest.raises(ValidationError, match="only failed"):
        DocumentProcessingResult(
            document_id=uuid4(),
            status=ProcessingStatus.COMPLETED,
            metadata=_metadata(),
            error=ErrorDetail(code="x", message="y"),
            created_at=datetime.now(UTC),
        )


def test_classification_confidence_bounds() -> None:
    with pytest.raises(ValidationError):
        ClassificationResult(document_type=DocumentType.INVOICE, confidence=1.5)
