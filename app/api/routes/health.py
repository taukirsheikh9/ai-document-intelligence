"""Health check endpoint."""

from fastapi import APIRouter

from app.api.dependencies import SettingsDep
from app.schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def health(settings: SettingsDep) -> HealthResponse:
    return HealthResponse(
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        llm_configured=settings.llm_configured,
        ocr_enabled=settings.ocr_enabled,
    )
