"""Shared FastAPI dependencies. Components are created once in ``create_app`` and stored on
``app.state`` so tests can build isolated app instances."""

import secrets
from typing import Annotated

from fastapi import Depends, Request, Security
from fastapi.security import APIKeyHeader

from app.core.config import Settings
from app.core.errors import AuthenticationError
from app.services.document_processor import DocumentProcessor
from app.services.document_store import DocumentStore

API_KEY_HEADER = "X-API-Key"

_api_key_header = APIKeyHeader(
    name=API_KEY_HEADER,
    auto_error=False,
    description="Required when the server is configured with an API key.",
)


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_document_store(request: Request) -> DocumentStore:
    return request.app.state.document_store


def get_document_processor(request: Request) -> DocumentProcessor:
    return request.app.state.document_processor


SettingsDep = Annotated[Settings, Depends(get_app_settings)]
DocumentStoreDep = Annotated[DocumentStore, Depends(get_document_store)]
DocumentProcessorDep = Annotated[DocumentProcessor, Depends(get_document_processor)]


def require_api_key(
    settings: SettingsDep, api_key: Annotated[str | None, Security(_api_key_header)]
) -> None:
    """Reject the request unless it carries the configured API key (no-op when unset)."""
    if settings.api_key is None:
        return
    expected = settings.api_key.get_secret_value().encode()
    if api_key is None or not secrets.compare_digest(api_key.encode(), expected):
        raise AuthenticationError(f"A valid API key is required in the {API_KEY_HEADER} header.")
