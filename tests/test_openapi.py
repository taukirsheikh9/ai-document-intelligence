from typing import Any

from fastapi.testclient import TestClient

from app.api.examples import COMPLETED_INVOICE_EXAMPLE, PENDING_EXAMPLE
from app.api.routes.document_types import DESCRIPTIONS
from app.core.config import Settings
from app.main import create_app
from app.schemas.documents import SUPPORTED_DOCUMENT_TYPES
from app.schemas.processing import DocumentProcessingResult
from app.validation.document_validation import REQUIRED_FIELDS

# --- document types --------------------------------------------------------------------


def test_document_types_lists_supported_types(client: TestClient) -> None:
    response = client.get("/api/v1/document-types")

    assert response.status_code == 200
    body = response.json()
    assert [item["document_type"] for item in body] == [
        "invoice",
        "receipt",
        "purchase_order",
        "contract",
    ]
    for item in body:
        assert item["required_fields"] == list(REQUIRED_FIELDS[item["document_type"]])
        assert item["description"]


def test_every_supported_type_has_a_description() -> None:
    assert set(DESCRIPTIONS) == SUPPORTED_DOCUMENT_TYPES


# --- OpenAPI ---------------------------------------------------------------------------


def test_openapi_lists_all_operations(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]

    assert {path: sorted(operations) for path, operations in paths.items()} == {
        "/api/v1/health": ["get"],
        "/api/v1/documents": ["get", "post"],
        "/api/v1/documents/{document_id}": ["delete", "get"],
        "/api/v1/document-types": ["get"],
    }


def test_examples_are_valid_results() -> None:
    completed = DocumentProcessingResult.model_validate(COMPLETED_INVOICE_EXAMPLE)
    DocumentProcessingResult.model_validate(PENDING_EXAMPLE)

    # The example is produced by the real validator, so it shows a realistic review case.
    assert [(i.code, i.field) for i in completed.validation_issues] == [
        ("uncertain_field", "payment_terms")
    ]
    assert completed.needs_review is True
    assert completed.confidence is not None


def test_openapi_includes_examples(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]

    def example(response: dict[str, Any]) -> DocumentProcessingResult:
        # FastAPI omits null values from the rendered schema; they parse back as defaults.
        return DocumentProcessingResult.model_validate(
            response["content"]["application/json"]["example"]
        )

    completed = DocumentProcessingResult.model_validate(COMPLETED_INVOICE_EXAMPLE)
    pending = DocumentProcessingResult.model_validate(PENDING_EXAMPLE)
    upload = paths["/api/v1/documents"]["post"]["responses"]
    assert example(paths["/api/v1/documents/{document_id}"]["get"]["responses"]["200"]) == completed
    assert example(upload["200"]) == completed
    assert example(upload["202"]) == pending


def test_docs_are_disabled_in_production(settings: Settings) -> None:
    app = create_app(settings.model_copy(update={"environment": "production"}))

    with TestClient(app) as client:
        assert client.get("/docs").status_code == 404
