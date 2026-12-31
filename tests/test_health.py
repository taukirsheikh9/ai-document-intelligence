from fastapi.testclient import TestClient

from app.core.middleware import REQUEST_ID_HEADER


def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "app_name": "AI Document Intelligence",
        "version": "0.1.0",
        "environment": "test",
        "llm_configured": False,
        "ocr_enabled": False,
    }


def test_generates_request_id(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert len(response.headers[REQUEST_ID_HEADER]) == 32


def test_echoes_valid_request_id(client: TestClient) -> None:
    response = client.get("/api/v1/health", headers={REQUEST_ID_HEADER: "abc-123"})

    assert response.headers[REQUEST_ID_HEADER] == "abc-123"


def test_replaces_unsafe_request_id(client: TestClient) -> None:
    unsafe = "bad id; <script>" + "x" * 100
    response = client.get("/api/v1/health", headers={REQUEST_ID_HEADER: unsafe})

    assert response.headers[REQUEST_ID_HEADER] != unsafe
    assert len(response.headers[REQUEST_ID_HEADER]) == 32
