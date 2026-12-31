from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from app.api.dependencies import API_KEY_HEADER
from app.core.config import Settings
from app.main import create_app
from tests.fakes import FakeLLMClient

API_KEY = "test-api-key-0123456789"


@pytest.fixture
def secured_app(settings: Settings, llm_client: FakeLLMClient) -> FastAPI:
    return create_app(
        settings.model_copy(update={"api_key": SecretStr(API_KEY)}), llm_client=llm_client
    )


@pytest.fixture
def secured_client(secured_app: FastAPI) -> Iterator[TestClient]:
    with TestClient(secured_app) as client:
        yield client


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/v1/documents"),
        ("POST", "/api/v1/documents"),
        ("GET", "/api/v1/documents/0b6f3c1e-8a4d-4f2b-9c57-2e1d6a9f4b10"),
        ("DELETE", "/api/v1/documents/0b6f3c1e-8a4d-4f2b-9c57-2e1d6a9f4b10"),
        ("GET", "/api/v1/document-types"),
    ],
)
@pytest.mark.parametrize("key", [None, "wrong-key", API_KEY + "x", ""])
def test_protected_endpoints_reject_missing_or_wrong_key(
    secured_client: TestClient, method: str, path: str, key: str | None
) -> None:
    headers = {} if key is None else {API_KEY_HEADER: key}

    response = secured_client.request(method, path, headers=headers)

    assert response.status_code == 401
    error = response.json()["error"]
    assert error["code"] == "unauthorized"
    assert API_KEY_HEADER in error["message"]


def test_rejected_upload_is_not_stored(
    secured_app: FastAPI, secured_client: TestClient, pdf_bytes: bytes
) -> None:
    secured_client.post(
        "/api/v1/documents", files={"file": ("invoice.pdf", pdf_bytes, "application/pdf")}
    )

    assert len(secured_app.state.document_store) == 0


def test_valid_key_is_accepted(secured_client: TestClient, pdf_bytes: bytes) -> None:
    headers = {API_KEY_HEADER: API_KEY}

    upload = secured_client.post(
        "/api/v1/documents",
        files={"file": ("invoice.pdf", pdf_bytes, "application/pdf")},
        params={"wait": "true"},
        headers=headers,
    )

    assert upload.status_code == 200
    assert secured_client.get("/api/v1/documents", headers=headers).json()["total"] == 1


def test_health_is_public(secured_client: TestClient) -> None:
    assert secured_client.get("/api/v1/health").status_code == 200


def test_no_key_configured_means_open_access(client: TestClient) -> None:
    assert client.get("/api/v1/documents").status_code == 200


def test_openapi_declares_api_key_scheme(secured_client: TestClient) -> None:
    schema = secured_client.get("/openapi.json").json()

    [scheme] = schema["components"]["securitySchemes"].values()
    assert scheme == {
        "type": "apiKey",
        "in": "header",
        "name": API_KEY_HEADER,
        "description": "Required when the server is configured with an API key.",
    }
    assert "security" in schema["paths"]["/api/v1/documents"]["get"]
    assert "security" not in schema["paths"]["/api/v1/health"]["get"]


@pytest.mark.parametrize("key", ["short", " " * 20, "x" * 15])
def test_weak_api_key_is_rejected(key: str) -> None:
    with pytest.raises(ValidationError, match="API_KEY"):
        Settings(_env_file=None, api_key=key)


def test_empty_api_key_env_is_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "")

    assert Settings(_env_file=None).api_key is None


def test_api_key_is_not_leaked_in_repr() -> None:
    settings = Settings(_env_file=None, api_key=API_KEY)

    assert API_KEY not in repr(settings)
