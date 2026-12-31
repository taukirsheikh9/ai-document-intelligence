"""Top-level API router aggregating all route modules."""

from typing import Any

from fastapi import APIRouter, Depends

from app.api.dependencies import require_api_key
from app.api.routes import document_types, documents, health
from app.schemas.errors import ErrorResponse

_AUTH_DEPENDENCIES = [Depends(require_api_key)]
_AUTH_RESPONSES: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse, "description": "Missing or invalid API key."}
}

api_router = APIRouter()
api_router.include_router(health.router)
for _router in (documents.router, document_types.router):
    api_router.include_router(_router, dependencies=_AUTH_DEPENDENCIES, responses=_AUTH_RESPONSES)
