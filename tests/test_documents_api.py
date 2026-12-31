from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.classification.classifier import LLMClassification, LLMDocumentClassifier
from app.core.config import Settings
from app.core.errors import LLMResponseError
from app.extraction.data_extractor import LLMDataExtractor
from app.llm.client import UnconfiguredLLMClient
from app.main import create_app
from app.models.document import UploadedDocument
from app.models.document_content import DocumentContent
from app.schemas.enums import DocumentType
from app.services.document_processor import DocumentProcessor
from app.validation.document_validation import DocumentValidator
from tests.fakes import FakeLLMClient
from tests.sample_documents import INVOICE_TEXT, make_encrypted_pdf, make_pdf

DOCUMENTS_URL = "/api/v1/documents"


def _upload(
    client: TestClient,
    data: bytes,
    filename: str = "invoice.pdf",
    content_type: str = "application/pdf",
    **params: str,
):
    return client.post(DOCUMENTS_URL, files={"file": (filename, data, content_type)}, params=params)


def test_upload_returns_accepted_and_location(client: TestClient, pdf_bytes: bytes) -> None:
    response = _upload(client, pdf_bytes)

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "pending"
    assert body["metadata"] == {
        "filename": "invoice.pdf",
        "content_type": "application/pdf",
        "size_bytes": len(pdf_bytes),
        "page_count": None,
        "text_extraction_method": None,
    }
    assert response.headers["Location"].endswith(f"{DOCUMENTS_URL}/{body['document_id']}")


def test_status_endpoint_reports_completed_after_background_processing(
    client: TestClient, pdf_bytes: bytes
) -> None:
    document_id = _upload(client, pdf_bytes).json()["document_id"]

    response = client.get(f"{DOCUMENTS_URL}/{document_id}")

    assert response.status_code == 200
    body = response.json()
    assert body["document_id"] == document_id
    assert body["status"] == "completed"
    assert body["completed_at"] is not None
    assert body["metadata"]["page_count"] == 1
    assert body["metadata"]["text_extraction_method"] == "native"


def test_wait_returns_final_result_synchronously(client: TestClient, png_bytes: bytes) -> None:
    response = _upload(client, png_bytes, "receipt.png", "image/png", wait="true")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["metadata"]["content_type"] == "image/png"
    # OCR is disabled in tests, so the image is left for the vision model.
    assert body["metadata"]["text_extraction_method"] == "vision"


def test_multi_page_pdf_reports_page_count(client: TestClient) -> None:
    response = _upload(client, make_pdf(INVOICE_TEXT, INVOICE_TEXT, ""), wait="true")

    metadata = response.json()["metadata"]
    assert metadata["page_count"] == 3
    assert metadata["text_extraction_method"] == "mixed"


def test_result_includes_classification(
    client: TestClient, llm_client: FakeLLMClient, pdf_bytes: bytes
) -> None:
    body = _upload(client, pdf_bytes, wait="true").json()

    assert body["classification"] == {
        "document_type": "invoice",
        "confidence": 0.95,
        "rationale": "Titled INVOICE and shows an invoice number and total.",
    }
    assert "INV-001" in llm_client.calls[0].text
    assert llm_client.calls[0].images == []


def test_result_includes_validation_and_review_flag(client: TestClient, pdf_bytes: bytes) -> None:
    body = _upload(client, pdf_bytes, wait="true").json()

    # The canned extraction has no vendor, which is required for invoices.
    [issue] = body["validation_issues"]
    assert issue["field"] == "vendor.name"
    assert issue["code"] == "missing_required_field"
    assert issue["severity"] == "warning"
    assert body["confidence"] == 0.95
    assert body["needs_review"] is True


def test_result_includes_extracted_fields(client: TestClient, pdf_bytes: bytes) -> None:
    extraction = _upload(client, pdf_bytes, wait="true").json()["extraction"]

    assert extraction["document_type"] == "invoice"
    assert extraction["invoice_number"] == {
        "value": "INV-001",
        "status": "extracted",
        "confidence": 0.95,
        "source": {"page": 1, "text_snippet": "Invoice Number: INV-001", "bbox": None},
        "note": None,
    }
    assert extraction["invoice_date"]["value"] == "2024-03-15"
    assert extraction["total_amount"]["value"] == "1190.00"
    assert extraction["due_date"] == {
        "value": None,
        "status": "missing",
        "confidence": 0.9,
        "source": None,
        "note": None,
    }
    assert extraction["vendor"]["name"]["status"] == "missing"
    assert extraction["line_items"] == []


def test_scanned_image_is_extracted_with_vision(
    client: TestClient, llm_client: FakeLLMClient, png_bytes: bytes
) -> None:
    body = _upload(client, png_bytes, "scan.png", "image/png", wait="true").json()

    assert body["extraction"]["invoice_number"]["value"] == "INV-001"
    _, extraction_call = llm_client.calls
    [image] = extraction_call.images
    assert image.detail == "high"


def test_scanned_image_is_classified_from_page_image(
    client: TestClient, llm_client: FakeLLMClient, png_bytes: bytes
) -> None:
    _upload(client, png_bytes, "scan.png", "image/png", wait="true")

    [image] = llm_client.calls[0].images
    assert image.data.startswith(b"\x89PNG")
    assert image.detail == "low"


def test_unknown_document_type_is_reported_as_warning(
    client: TestClient, llm_client: FakeLLMClient, pdf_bytes: bytes
) -> None:
    llm_client.responses[LLMClassification] = LLMClassification(
        rationale="A cooking recipe.", document_type=DocumentType.UNKNOWN, confidence=0.9
    )

    body = _upload(client, pdf_bytes, wait="true").json()

    assert body["status"] == "completed"
    assert body["classification"]["document_type"] == "unknown"
    assert body["extraction"] is None
    assert body["validation_issues"][0]["code"] == "unsupported_document_type"
    assert body["confidence"] is None
    assert body["needs_review"] is True
    assert len(llm_client.calls) == 1


def test_llm_failure_marks_document_failed(
    client: TestClient, llm_client: FakeLLMClient, pdf_bytes: bytes
) -> None:
    llm_client.responses[LLMClassification] = LLMResponseError("Model refused.")

    body = _upload(client, pdf_bytes, wait="true").json()

    assert body["status"] == "failed"
    assert body["error"]["code"] == "llm_invalid_response"
    assert body["metadata"]["page_count"] == 1


def test_processing_without_llm_configured_fails_clearly(
    settings: Settings, pdf_bytes: bytes
) -> None:
    with TestClient(create_app(settings)) as client:
        body = _upload(client, pdf_bytes, wait="true").json()

    assert body["status"] == "failed"
    assert body["error"]["code"] == "llm_not_configured"


def test_filename_is_sanitised(client: TestClient, pdf_bytes: bytes) -> None:
    response = _upload(client, pdf_bytes, filename="../../secret/invoice.pdf")

    assert response.json()["metadata"]["filename"] == "invoice.pdf"


@pytest.mark.parametrize(
    ("data", "filename", "content_type", "status_code", "code"),
    [
        (b"", "invoice.pdf", "application/pdf", 400, "empty_file"),
        (b"not really a pdf", "invoice.pdf", "application/pdf", 422, "malformed_file"),
        (b"plain text", "notes.txt", "text/plain", 415, "unsupported_file_type"),
    ],
)
def test_rejects_invalid_files(
    client: TestClient,
    data: bytes,
    filename: str,
    content_type: str,
    status_code: int,
    code: str,
) -> None:
    response = _upload(client, data, filename, content_type)

    assert response.status_code == status_code
    error = response.json()["error"]
    assert error["code"] == code
    assert error["request_id"] == response.headers["X-Request-ID"]


def test_rejects_oversized_file(settings: Settings, pdf_bytes: bytes) -> None:
    app = create_app(settings.model_copy(update={"max_upload_size_mb": 1}))
    oversized = pdf_bytes + b"\x00" * (1024 * 1024)

    with TestClient(app) as client:
        response = _upload(client, oversized)

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "file_too_large"


def test_missing_file_field_is_a_validation_error(client: TestClient) -> None:
    response = client.post(DOCUMENTS_URL, data={"something": "else"})

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["details"][0]["loc"] == ["body", "file"]


def test_unknown_document_returns_not_found(client: TestClient) -> None:
    response = client.get(f"{DOCUMENTS_URL}/00000000-0000-0000-0000-000000000000")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_not_found"


def test_invalid_document_id_is_a_validation_error(client: TestClient) -> None:
    response = client.get(f"{DOCUMENTS_URL}/not-a-uuid")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


class _CrashingExtractor:
    async def extract(self, document: UploadedDocument) -> DocumentContent:
        raise RuntimeError("internal detail")


@pytest.fixture
def crashing_client(app: FastAPI) -> Iterator[TestClient]:
    llm = UnconfiguredLLMClient()
    app.state.document_processor = DocumentProcessor(
        app.state.document_store,
        _CrashingExtractor(),
        LLMDocumentClassifier(llm, max_pages=1, max_chars=1000),
        LLMDataExtractor(llm, max_chars=1000),
        validator=DocumentValidator(min_classification_confidence=0.6, min_field_confidence=0.7),
    )
    with TestClient(app) as test_client:
        yield test_client


def test_processing_failure_is_visible_via_status_endpoint(
    crashing_client: TestClient, pdf_bytes: bytes
) -> None:
    upload = _upload(crashing_client, pdf_bytes)
    assert upload.status_code == 202

    body = crashing_client.get(f"{DOCUMENTS_URL}/{upload.json()['document_id']}").json()

    assert body["status"] == "failed"
    assert body["error"]["code"] == "processing_failed"
    assert "internal detail" not in str(body)


@pytest.mark.parametrize(
    ("data", "code"),
    [
        (make_encrypted_pdf(), "encrypted_document"),
        (b"%PDF-1.7\n" + b"corrupted body " * 50, "malformed_file"),
        (make_pdf(INVOICE_TEXT)[:300], "malformed_file"),
    ],
    ids=["encrypted", "corrupted", "truncated"],
)
def test_unreadable_pdf_fails_processing_with_specific_error(
    client: TestClient, data: bytes, code: str
) -> None:
    document_id = _upload(client, data).json()["document_id"]

    body = client.get(f"{DOCUMENTS_URL}/{document_id}").json()

    assert body["status"] == "failed"
    assert body["error"]["code"] == code


def test_too_many_pages_fails_processing(settings: Settings) -> None:
    app = create_app(settings.model_copy(update={"max_pages": 2}))

    with TestClient(app) as client:
        response = _upload(client, make_pdf("a", "b", "c"), wait="true")

    error = response.json()["error"]
    assert error["code"] == "too_many_pages"
    assert error["details"] == {"page_count": 3, "max_pages": 2}
