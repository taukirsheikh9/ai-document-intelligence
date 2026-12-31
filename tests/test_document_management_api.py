import asyncio
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.classification.classifier import LLMClassification
from app.core.errors import LLMUnavailableError
from app.schemas.enums import ProcessingStatus
from app.schemas.processing import DocumentMetadata, DocumentProcessingResult
from tests.fakes import FakeLLMClient

DOCUMENTS_URL = "/api/v1/documents"


def _upload(client: TestClient, data: bytes, filename: str = "invoice.pdf") -> dict[str, Any]:
    response = client.post(
        DOCUMENTS_URL,
        files={"file": (filename, data, "application/pdf")},
        params={"wait": "true"},
    )
    assert response.status_code == 200
    return response.json()


def _save_pending(app: FastAPI) -> DocumentProcessingResult:
    record = DocumentProcessingResult(
        document_id=uuid4(),
        status=ProcessingStatus.PENDING,
        metadata=DocumentMetadata(
            filename="busy.pdf", content_type="application/pdf", size_bytes=1
        ),
        created_at=datetime.now(UTC),
    )
    asyncio.run(app.state.document_store.save(record))
    return record


# --- listing ---------------------------------------------------------------------------


def test_list_is_empty_initially(client: TestClient) -> None:
    response = client.get(DOCUMENTS_URL)

    assert response.status_code == 200
    assert response.json() == {"items": [], "total": 0, "limit": 20, "offset": 0}


def test_list_returns_summaries(client: TestClient, pdf_bytes: bytes) -> None:
    uploaded = _upload(client, pdf_bytes)

    body = client.get(DOCUMENTS_URL).json()

    assert body["total"] == 1
    assert body["items"] == [
        {
            "document_id": uploaded["document_id"],
            "status": "completed",
            "filename": "invoice.pdf",
            "document_type": "invoice",
            "confidence": uploaded["confidence"],
            "needs_review": uploaded["needs_review"],
            "created_at": uploaded["created_at"],
            "completed_at": uploaded["completed_at"],
        }
    ]


def test_list_paginates(client: TestClient, pdf_bytes: bytes) -> None:
    ids = {_upload(client, pdf_bytes, f"doc{i}.pdf")["document_id"] for i in range(3)}

    first = client.get(DOCUMENTS_URL, params={"limit": 2}).json()
    second = client.get(DOCUMENTS_URL, params={"limit": 2, "offset": 2}).json()

    assert (first["total"], first["limit"], first["offset"]) == (3, 2, 0)
    assert (second["total"], second["offset"]) == (3, 2)
    assert len(first["items"]) == 2
    assert len(second["items"]) == 1
    assert {item["document_id"] for item in first["items"] + second["items"]} == ids


def test_list_filters(
    app: FastAPI, client: TestClient, llm_client: FakeLLMClient, pdf_bytes: bytes
) -> None:
    completed = _upload(client, pdf_bytes)
    llm_client.responses[LLMClassification] = LLMUnavailableError("Down.")
    failed = _upload(client, pdf_bytes)
    pending = _save_pending(app)

    def ids(**params: str) -> list[str]:
        items = client.get(DOCUMENTS_URL, params=params).json()["items"]
        return [item["document_id"] for item in items]

    assert ids(status="completed") == [completed["document_id"]]
    assert ids(status="failed") == [failed["document_id"]]
    assert ids(status="pending") == [str(pending.document_id)]
    assert ids(document_type="invoice") == [completed["document_id"]]
    assert ids(document_type="receipt") == []
    assert ids(needs_review="true") == [completed["document_id"]]
    assert ids(status="completed", needs_review="false") == []


@pytest.mark.parametrize(
    "params",
    [{"limit": 0}, {"limit": 101}, {"offset": -1}, {"status": "done"}, {"document_type": "memo"}],
)
def test_list_rejects_invalid_parameters(client: TestClient, params: dict[str, Any]) -> None:
    response = client.get(DOCUMENTS_URL, params=params)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


# --- deletion --------------------------------------------------------------------------


def test_delete_removes_result(client: TestClient, pdf_bytes: bytes) -> None:
    document_id = _upload(client, pdf_bytes)["document_id"]

    response = client.delete(f"{DOCUMENTS_URL}/{document_id}")

    assert response.status_code == 204
    assert response.content == b""
    assert client.get(f"{DOCUMENTS_URL}/{document_id}").status_code == 404
    assert client.get(DOCUMENTS_URL).json()["total"] == 0


def test_delete_failed_result(
    client: TestClient, llm_client: FakeLLMClient, pdf_bytes: bytes
) -> None:
    llm_client.responses[LLMClassification] = LLMUnavailableError("Down.")
    document_id = _upload(client, pdf_bytes)["document_id"]

    assert client.delete(f"{DOCUMENTS_URL}/{document_id}").status_code == 204


def test_delete_unknown_document(client: TestClient) -> None:
    response = client.delete(f"{DOCUMENTS_URL}/{uuid4()}")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_not_found"


def test_delete_in_progress_document_conflicts(app: FastAPI, client: TestClient) -> None:
    record = _save_pending(app)

    response = client.delete(f"{DOCUMENTS_URL}/{record.document_id}")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_in_progress"
    assert client.get(f"{DOCUMENTS_URL}/{record.document_id}").status_code == 200


def test_delete_rejects_invalid_id(client: TestClient) -> None:
    assert client.delete(f"{DOCUMENTS_URL}/not-a-uuid").status_code == 422
