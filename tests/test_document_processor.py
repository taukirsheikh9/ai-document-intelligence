from datetime import date
from decimal import Decimal

import pytest

from app.core.errors import AppError, LLMResponseError, LLMUnavailableError, MalformedFileError
from app.extraction.data_extractor import ExtractionOutput
from app.models.document import UploadedDocument
from app.models.document_content import DocumentContent, PageContent, TextSource
from app.schemas.classification import ClassificationResult
from app.schemas.common import CurrencyField, DateField, DecimalField, StrField
from app.schemas.documents import InvoiceData, Party, ReceiptData
from app.schemas.enums import DocumentType, ProcessingStatus, TextExtractionMethod
from app.schemas.processing import ValidationIssue, ValidationSeverity
from app.services.document_processor import DocumentProcessor
from app.services.document_store import InMemoryDocumentStore
from app.validation.document_validation import DocumentValidator

pytestmark = pytest.mark.anyio

VALIDATOR = DocumentValidator(min_classification_confidence=0.6, min_field_confidence=0.7)
INVOICE_RESULT = ClassificationResult(
    document_type=DocumentType.INVOICE, confidence=0.9, rationale="Titled INVOICE."
)
INVOICE_OUTPUT = ExtractionOutput(
    data=InvoiceData(
        invoice_number=StrField.extracted("INV-001", confidence=0.8),
        invoice_date=DateField.extracted(date(2024, 3, 15), confidence=0.8),
        vendor=Party(name=StrField.extracted("ACME GmbH", confidence=0.8)),
        total_amount=DecimalField.extracted(Decimal("1190.00"), confidence=0.8),
        currency=CurrencyField.extracted("EUR", confidence=0.8),
    )
)


class StubTextExtractor:
    def __init__(self, outcome: DocumentContent | Exception) -> None:
        self._outcome = outcome
        self.calls: list[UploadedDocument] = []

    async def extract(self, document: UploadedDocument) -> DocumentContent:
        self.calls.append(document)
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


class StubClassifier:
    def __init__(self, outcome: ClassificationResult | Exception) -> None:
        self._outcome = outcome
        self.calls: list[DocumentContent] = []

    async def classify(self, content: DocumentContent) -> ClassificationResult:
        self.calls.append(content)
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


class StubDataExtractor:
    def __init__(self, outcome: ExtractionOutput | Exception) -> None:
        self._outcome = outcome
        self.calls: list[tuple[DocumentContent, DocumentType]] = []

    async def extract(
        self, content: DocumentContent, document_type: DocumentType
    ) -> ExtractionOutput:
        self.calls.append((content, document_type))
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


TWO_PAGE_CONTENT = DocumentContent(
    pages=(
        PageContent(1, "INVOICE INV-001", TextSource.NATIVE),
        PageContent(2, "", TextSource.NONE, image_png=b"png"),
    )
)


@pytest.fixture
def store() -> InMemoryDocumentStore:
    return InMemoryDocumentStore(max_items=10)


@pytest.fixture
def document(pdf_bytes: bytes) -> UploadedDocument:
    return UploadedDocument(filename="invoice.pdf", content_type="application/pdf", data=pdf_bytes)


def _processor(
    store: InMemoryDocumentStore,
    outcome: DocumentContent | Exception = TWO_PAGE_CONTENT,
    classification: ClassificationResult | Exception = INVOICE_RESULT,
    extraction: ExtractionOutput | Exception = INVOICE_OUTPUT,
) -> DocumentProcessor:
    return DocumentProcessor(
        store,
        StubTextExtractor(outcome),
        StubClassifier(classification),
        StubDataExtractor(extraction),
        validator=VALIDATOR,
    )


async def test_register_creates_pending_record(
    store: InMemoryDocumentStore, document: UploadedDocument
) -> None:
    record = await _processor(store).register(document)

    assert record.status is ProcessingStatus.PENDING
    assert record.metadata.filename == "invoice.pdf"
    assert record.metadata.size_bytes == document.size_bytes
    assert record.metadata.page_count is None
    assert record.completed_at is None
    assert await store.get(record.document_id) == record


async def test_process_runs_all_stages(
    store: InMemoryDocumentStore, document: UploadedDocument
) -> None:
    extractor = StubTextExtractor(TWO_PAGE_CONTENT)
    classifier = StubClassifier(INVOICE_RESULT)
    data_extractor = StubDataExtractor(INVOICE_OUTPUT)
    processor = DocumentProcessor(
        store, extractor, classifier, data_extractor, validator=VALIDATOR
    )
    record = await processor.register(document)

    result = await processor.process(record, document)

    assert extractor.calls == [document]
    assert classifier.calls == [TWO_PAGE_CONTENT]
    assert data_extractor.calls == [(TWO_PAGE_CONTENT, DocumentType.INVOICE)]
    assert result.status is ProcessingStatus.COMPLETED
    assert result.error is None
    assert result.metadata.page_count == 2
    assert result.metadata.text_extraction_method is TextExtractionMethod.MIXED
    assert result.classification == INVOICE_RESULT
    assert result.extraction == INVOICE_OUTPUT.data
    assert result.validation_issues == []
    assert result.confidence == 0.8
    assert result.needs_review is False
    assert result.completed_at is not None
    assert result.completed_at >= result.created_at
    assert await store.get(record.document_id) == result


@pytest.mark.parametrize(
    ("classification", "code"),
    [
        (
            ClassificationResult(document_type=DocumentType.UNKNOWN, confidence=0.9),
            "unsupported_document_type",
        ),
        (
            ClassificationResult(document_type=DocumentType.INVOICE, confidence=0.59),
            "low_classification_confidence",
        ),
    ],
)
async def test_uncertain_classification_completes_with_warning(
    store: InMemoryDocumentStore,
    document: UploadedDocument,
    classification: ClassificationResult,
    code: str,
) -> None:
    processor = _processor(store, classification=classification)

    result = await processor.process(await processor.register(document), document)

    assert result.status is ProcessingStatus.COMPLETED
    assert result.classification == classification
    assert [issue.code for issue in result.validation_issues] == [code]
    assert result.validation_issues[0].severity == "warning"
    assert result.needs_review is True


async def test_confidence_at_threshold_has_no_warning(
    store: InMemoryDocumentStore, document: UploadedDocument
) -> None:
    classification = ClassificationResult(document_type=DocumentType.INVOICE, confidence=0.6)
    processor = _processor(store, classification=classification)

    result = await processor.process(await processor.register(document), document)

    assert result.validation_issues == []


async def test_unknown_document_is_not_extracted(
    store: InMemoryDocumentStore, document: UploadedDocument
) -> None:
    data_extractor = StubDataExtractor(INVOICE_OUTPUT)
    processor = DocumentProcessor(
        store,
        StubTextExtractor(TWO_PAGE_CONTENT),
        StubClassifier(ClassificationResult(document_type=DocumentType.UNKNOWN, confidence=0.9)),
        data_extractor,
        validator=VALIDATOR,
    )

    result = await processor.process(await processor.register(document), document)

    assert result.status is ProcessingStatus.COMPLETED
    assert result.extraction is None
    assert result.confidence is None
    assert result.needs_review is True
    assert data_extractor.calls == []


async def test_low_confidence_document_is_still_extracted(
    store: InMemoryDocumentStore, document: UploadedDocument
) -> None:
    receipt = ClassificationResult(document_type=DocumentType.RECEIPT, confidence=0.3)
    processor = _processor(
        store, classification=receipt, extraction=ExtractionOutput(data=ReceiptData())
    )

    result = await processor.process(await processor.register(document), document)

    assert result.extraction == ReceiptData()
    assert result.validation_issues[0].code == "low_classification_confidence"


async def test_extraction_is_validated(
    store: InMemoryDocumentStore, document: UploadedDocument
) -> None:
    data = INVOICE_OUTPUT.data.model_copy(
        update={"due_date": DateField.extracted(date(2024, 1, 1), confidence=0.8)}
    )
    processor = _processor(store, extraction=ExtractionOutput(data=data))

    result = await processor.process(await processor.register(document), document)

    assert [(i.code, i.field) for i in result.validation_issues] == [
        ("invalid_date_order", "due_date")
    ]
    assert result.needs_review is True


async def test_extraction_issues_are_recorded(
    store: InMemoryDocumentStore, document: UploadedDocument
) -> None:
    issue = ValidationIssue(
        code="content_truncated", severity=ValidationSeverity.WARNING, message="Truncated."
    )
    output = ExtractionOutput(data=INVOICE_OUTPUT.data, issues=(issue,))
    processor = _processor(store, extraction=output)

    result = await processor.process(await processor.register(document), document)

    assert result.validation_issues == [issue]
    assert result.needs_review is True


async def test_extraction_error_fails_but_keeps_classification(
    store: InMemoryDocumentStore, document: UploadedDocument
) -> None:
    processor = _processor(store, extraction=LLMResponseError("Refused."))

    result = await processor.process(await processor.register(document), document)

    assert result.status is ProcessingStatus.FAILED
    assert result.error is not None
    assert result.error.code == "llm_invalid_response"
    assert result.classification == INVOICE_RESULT
    assert result.extraction is None


async def test_classifier_error_fails_but_keeps_extraction_metadata(
    store: InMemoryDocumentStore, document: UploadedDocument
) -> None:
    processor = _processor(store, classification=LLMUnavailableError("LLM down."))
    record = await processor.register(document)

    result = await processor.process(record, document)

    assert result.status is ProcessingStatus.FAILED
    assert result.error is not None
    assert result.error.code == "llm_unavailable"
    assert result.metadata.text_extraction_method is TextExtractionMethod.MIXED
    assert await store.get(record.document_id) == result


async def test_extraction_error_marks_document_failed(
    store: InMemoryDocumentStore, document: UploadedDocument
) -> None:
    processor = _processor(store, MalformedFileError("The file could not be opened."))
    record = await processor.register(document)

    result = await processor.process(record, document)

    assert result.status is ProcessingStatus.FAILED
    assert result.error is not None
    assert result.error.code == "malformed_file"
    assert result.error.message == "The file could not be opened."
    assert result.metadata.page_count is None
    assert await store.get(record.document_id) == result


async def test_custom_app_error_keeps_code_and_details(
    store: InMemoryDocumentStore, document: UploadedDocument
) -> None:
    error = AppError("Too long.", code="too_many_pages", details={"max_pages": 1})
    processor = _processor(store, error)

    result = await processor.process(await processor.register(document), document)

    assert result.error is not None
    assert result.error.code == "too_many_pages"
    assert result.error.details == {"max_pages": 1}


async def test_unexpected_error_is_recorded_without_leaking_details(
    store: InMemoryDocumentStore, document: UploadedDocument
) -> None:
    processor = _processor(store, RuntimeError("db password=hunter2"))
    record = await processor.register(document)

    result = await processor.process(record, document)

    assert result.status is ProcessingStatus.FAILED
    assert result.error is not None
    assert result.error.code == "processing_failed"
    assert "hunter2" not in result.model_dump_json()
