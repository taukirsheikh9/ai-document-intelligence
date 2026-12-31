import pytest
from pydantic import ValidationError

from app.core.config import Settings

_ENV_VARS = (
    "OPENAI_API_KEY",
    "API_KEY",
    "MAX_UPLOAD_SIZE_MB",
    "LOG_LEVEL",
    "OCR_ENABLED",
    "OCR_PROVIDER",
    "OCR_LANGUAGE",
    "TESSDATA_DIR",
    "API_PREFIX",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.api_prefix == "/api/v1"
    assert settings.max_upload_size_mb == 10
    assert settings.max_upload_size_bytes == 10 * 1024 * 1024
    assert settings.llm_configured is False
    assert settings.ocr_enabled is False


def test_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "5")
    monkeypatch.setenv("LOG_LEVEL", "debug")

    settings = Settings(_env_file=None)

    assert settings.max_upload_size_bytes == 5 * 1024 * 1024
    assert settings.log_level == "DEBUG"


@pytest.mark.parametrize("value", ["0", "-1", "101", "abc"])
def test_rejects_invalid_upload_size(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("prefix", ["api", "/api/", "/api v1"])
def test_rejects_invalid_api_prefix(prefix: str) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_prefix=prefix)


def test_api_key_is_secret_and_marks_llm_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret")

    settings = Settings(_env_file=None)

    assert settings.llm_configured is True
    assert "sk-test-secret" not in repr(settings)
    assert "sk-test-secret" not in str(settings.model_dump())


def test_empty_api_key_is_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")

    assert Settings(_env_file=None).llm_configured is False


def test_ocr_enabled_requires_provider() -> None:
    with pytest.raises(ValidationError, match="OCR_PROVIDER"):
        Settings(_env_file=None, ocr_enabled=True, ocr_provider="none")

    assert Settings(_env_file=None, ocr_enabled=True, ocr_provider="tesseract").ocr_enabled


@pytest.mark.parametrize("language", ["eng", "eng+deu", "chi_sim"])
def test_accepts_valid_ocr_languages(language: str) -> None:
    assert Settings(_env_file=None, ocr_language=language).ocr_language == language


@pytest.mark.parametrize("language", ["", "eng;rm -rf /", "eng+", "../eng"])
def test_rejects_invalid_ocr_languages(language: str) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ocr_language=language)
