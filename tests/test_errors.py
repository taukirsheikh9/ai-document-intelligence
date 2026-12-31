from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.errors import AppError


class _TeapotError(AppError):
    status_code = 418
    code = "teapot"


@pytest.fixture
def error_client(app: FastAPI) -> Iterator[TestClient]:
    @app.get("/test/app-error")
    def raise_app_error() -> None:
        raise _TeapotError("I am a teapot.", details={"hint": "brew coffee elsewhere"})

    @app.get("/test/crash")
    def crash() -> None:
        raise RuntimeError("secret internal detail")

    @app.get("/test/typed")
    def typed(count: int) -> dict[str, int]:
        return {"count": count}

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_app_error_is_rendered_as_envelope(error_client: TestClient) -> None:
    response = error_client.get("/test/app-error", headers={"X-Request-ID": "req-1"})

    assert response.status_code == 418
    assert response.json() == {
        "error": {
            "code": "teapot",
            "message": "I am a teapot.",
            "details": {"hint": "brew coffee elsewhere"},
            "request_id": "req-1",
        }
    }


def test_unknown_route_returns_not_found(error_client: TestClient) -> None:
    response = error_client.get("/does-not-exist")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_wrong_method_returns_method_not_allowed(error_client: TestClient) -> None:
    response = error_client.post("/api/v1/health")

    assert response.status_code == 405
    assert response.json()["error"]["code"] == "method_not_allowed"


def test_request_validation_error_is_structured(error_client: TestClient) -> None:
    response = error_client.get("/test/typed", params={"count": "not-a-number"})

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["details"][0]["loc"] == ["query", "count"]
    assert set(error["details"][0]) == {"loc", "message", "type"}


def test_unhandled_exception_does_not_leak_details(error_client: TestClient) -> None:
    response = error_client.get("/test/crash", headers={"X-Request-ID": "req-crash"})

    assert response.status_code == 500
    error = response.json()["error"]
    assert error["code"] == "internal_error"
    assert error["request_id"] == "req-crash"
    assert "secret" not in response.text
