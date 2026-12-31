"""Application configuration loaded from environment variables and an optional ``.env`` file."""

from functools import lru_cache
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Environment = Literal["development", "test", "production"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
OCRProvider = Literal["none", "tesseract"]

_BYTES_PER_MB = 1024 * 1024
_MIN_API_KEY_LENGTH = 16


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    # --- Application ---
    app_name: str = "AI Document Intelligence"
    app_version: str = "0.1.0"
    environment: Environment = "development"
    log_level: LogLevel = "INFO"
    api_prefix: str = Field(default="/api/v1", pattern=r"^/[A-Za-z0-9/_-]*[A-Za-z0-9_-]$")
    # When set, document endpoints require it in the X-API-Key header (health stays public).
    api_key: SecretStr | None = None

    # --- Upload limits ---
    max_upload_size_mb: int = Field(default=10, gt=0, le=100)
    max_pages: int = Field(default=50, gt=0, le=500)

    # --- Processing ---
    document_store_max_items: int = Field(default=1000, gt=0)

    # --- Text extraction ---
    # Pages whose text layer has fewer non-whitespace characters are treated as scanned.
    min_text_chars_per_page: int = Field(default=20, ge=1)
    # Rendering of pages without usable text, passed to a vision-capable model.
    page_image_dpi: int = Field(default=150, ge=72, le=300)
    page_image_max_px: int = Field(default=2048, ge=512, le=4096)

    # --- LLM ---
    openai_api_key: SecretStr | None = None
    openai_model: str = Field(default="gpt-4o-mini", min_length=1)
    openai_timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    openai_max_retries: int = Field(default=2, ge=0, le=10)
    # None uses the model's default (some reasoning models reject a custom temperature).
    openai_temperature: float | None = Field(default=None, ge=0.0, le=2.0)

    # --- Classification ---
    # Only the start of a document is needed to classify it; this bounds token usage.
    classification_max_pages: int = Field(default=3, ge=1, le=20)
    classification_max_chars: int = Field(default=8000, ge=500, le=100_000)

    # --- Field extraction ---
    # Upper bound on document text sent for extraction; longer documents are truncated
    # (reported as a warning). Pages without text are always sent as images.
    extraction_max_chars: int = Field(default=60_000, ge=1000, le=400_000)

    # --- OCR ---
    ocr_enabled: bool = False
    ocr_provider: OCRProvider = "none"
    ocr_language: str = Field(default="eng", pattern=r"^[A-Za-z_]+(\+[A-Za-z_]+)*$")
    ocr_dpi: int = Field(default=300, ge=72, le=600)
    tessdata_dir: str | None = None

    # --- Confidence thresholds ---
    classification_min_confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    extraction_min_confidence: float = Field(default=0.7, ge=0.0, le=1.0)

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value

    @field_validator("api_key")
    @classmethod
    def _check_api_key_strength(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and len(value.get_secret_value().strip()) < _MIN_API_KEY_LENGTH:
            raise ValueError(f"API_KEY must be at least {_MIN_API_KEY_LENGTH} characters")
        return value

    @model_validator(mode="after")
    def _check_ocr_provider(self) -> Self:
        if self.ocr_enabled and self.ocr_provider == "none":
            raise ValueError("OCR_PROVIDER must be set when OCR_ENABLED is true")
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * _BYTES_PER_MB

    @property
    def llm_configured(self) -> bool:
        return (
            self.openai_api_key is not None
            and bool(self.openai_api_key.get_secret_value().strip())
        )

    @property
    def is_production(self) -> bool:
        return self.environment == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()
