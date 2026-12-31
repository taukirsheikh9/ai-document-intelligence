"""OpenAPI response examples, built from the real models and validator so they cannot drift
from the actual response format."""

from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from app.schemas.classification import ClassificationResult
from app.schemas.common import (
    CurrencyField,
    DateField,
    DecimalField,
    SourceLocation,
    StrField,
)
from app.schemas.documents import InvoiceData, LineItem, Party
from app.schemas.enums import DocumentType, ProcessingStatus, TextExtractionMethod
from app.schemas.processing import DocumentMetadata, DocumentProcessingResult
from app.validation.document_validation import DocumentValidator

_DOCUMENT_ID = UUID("0b6f3c1e-8a4d-4f2b-9c57-2e1d6a9f4b10")
_CREATED_AT = datetime(2024, 3, 18, 9, 30, 0, tzinfo=UTC)


def _found(value: str | date | Decimal, snippet: str, confidence: float = 0.97) -> Any:
    source = SourceLocation(page=1, text_snippet=snippet)
    if isinstance(value, Decimal):
        return DecimalField.extracted(value, confidence=confidence, source=source)
    if isinstance(value, date):
        return DateField.extracted(value, confidence=confidence, source=source)
    return StrField.extracted(value, confidence=confidence, source=source)


def _completed_invoice() -> DocumentProcessingResult:
    classification = ClassificationResult(
        document_type=DocumentType.INVOICE,
        confidence=0.97,
        rationale="Titled 'INVOICE' with an invoice number, due date and amount payable.",
    )
    extraction = InvoiceData(
        invoice_number=_found("INV-2024-0042", "Invoice No.: INV-2024-0042", 0.99),
        invoice_date=_found(date(2024, 3, 15), "Invoice date: 15.03.2024"),
        due_date=_found(date(2024, 4, 14), "Due date: 14.04.2024"),
        vendor=Party(
            name=_found("ACME Office Supplies GmbH", "ACME Office Supplies GmbH"),
            tax_id=_found("DE123456789", "VAT ID: DE123456789", 0.95),
        ),
        customer=Party(name=_found("Globex Corporation", "Bill to: Globex Corporation")),
        currency=CurrencyField.extracted(
            "EUR",
            confidence=0.96,
            source=SourceLocation(page=1, text_snippet="Total: 1.190,00 EUR"),
        ),
        subtotal=_found(Decimal("1000.00"), "Net amount: 1.000,00"),
        tax_amount=_found(Decimal("190.00"), "VAT 19%: 190,00"),
        total_amount=_found(Decimal("1190.00"), "Total: 1.190,00 EUR", 0.98),
        payment_terms=StrField.uncertain(
            "Net 30",
            confidence=0.5,
            source=SourceLocation(page=1, text_snippet="Payment: Net 3? days"),
            note="Partly covered by a stamp; the last digit is unclear.",
        ),
        line_items=[
            LineItem(
                description=_found("Ergonomic office chair", "Ergonomic office chair"),
                quantity=_found(Decimal("4"), "4"),
                unit_price=_found(Decimal("250.00"), "250,00"),
                amount=_found(Decimal("1000.00"), "1.000,00"),
            )
        ],
    )
    validator = DocumentValidator(min_classification_confidence=0.6, min_field_confidence=0.7)
    issues = [
        *validator.check_classification(classification),
        *validator.check_extraction(extraction),
    ]
    assessment = validator.assess(classification, extraction, issues)
    return DocumentProcessingResult(
        document_id=_DOCUMENT_ID,
        status=ProcessingStatus.COMPLETED,
        metadata=DocumentMetadata(
            filename="invoice-2024-0042.pdf",
            content_type="application/pdf",
            size_bytes=48213,
            page_count=1,
            text_extraction_method=TextExtractionMethod.NATIVE,
        ),
        classification=classification,
        extraction=extraction,
        validation_issues=issues,
        confidence=assessment.confidence,
        needs_review=assessment.needs_review,
        created_at=_CREATED_AT,
        completed_at=datetime(2024, 3, 18, 9, 30, 6, tzinfo=UTC),
    )


def _pending() -> DocumentProcessingResult:
    return DocumentProcessingResult(
        document_id=_DOCUMENT_ID,
        status=ProcessingStatus.PENDING,
        metadata=DocumentMetadata(
            filename="invoice-2024-0042.pdf", content_type="application/pdf", size_bytes=48213
        ),
        created_at=_CREATED_AT,
    )


COMPLETED_INVOICE_EXAMPLE: dict[str, Any] = _completed_invoice().model_dump(mode="json")
PENDING_EXAMPLE: dict[str, Any] = _pending().model_dump(mode="json")
