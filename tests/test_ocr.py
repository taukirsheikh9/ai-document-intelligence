from pathlib import Path

import pymupdf
import pytest

from app.core.config import Settings
from app.core.errors import ConfigurationError
from app.extraction.ocr import TesseractOCREngine, create_ocr_engine
from app.extraction.text_extraction import PyMuPDFTextExtractor
from app.main import create_app
from app.models.document import UploadedDocument
from app.models.document_content import TextSource
from tests.sample_documents import INVOICE_TEXT, make_scanned_pdf, render_text_image


def _tesseract_available() -> bool:
    try:
        TesseractOCREngine()
    except ConfigurationError:
        return False
    return True


requires_tesseract = pytest.mark.skipif(
    not _tesseract_available(), reason="Tesseract OCR is not installed"
)


def _ocr_settings(settings: Settings, **overrides: object) -> Settings:
    return settings.model_copy(
        update={"ocr_enabled": True, "ocr_provider": "tesseract", **overrides}
    )


def test_ocr_disabled_creates_no_engine(settings: Settings) -> None:
    assert create_ocr_engine(settings) is None


def test_ocr_enabled_creates_tesseract_engine(settings: Settings, tmp_path: Path) -> None:
    engine = create_ocr_engine(_ocr_settings(settings, tessdata_dir=str(tmp_path)))

    assert isinstance(engine, TesseractOCREngine)


def test_missing_tessdata_dir_is_a_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="tessdata directory not found"):
        TesseractOCREngine(tessdata_dir=str(tmp_path / "missing"))


def test_missing_tesseract_installation_is_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def not_installed() -> str:
        raise RuntimeError("No tessdata specified and Tesseract is not installed")

    monkeypatch.setattr(pymupdf, "get_tessdata", not_installed)

    with pytest.raises(ConfigurationError, match="Tesseract could not be found"):
        TesseractOCREngine()


def test_app_fails_fast_when_ocr_is_misconfigured(settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        create_app(_ocr_settings(settings, tessdata_dir=str(tmp_path / "missing")))


@requires_tesseract
def test_tesseract_recognizes_rendered_text() -> None:
    text = TesseractOCREngine().recognize(render_text_image("Invoice Number: INV-001"))

    assert "INV-001" in text


@requires_tesseract
@pytest.mark.anyio
async def test_scanned_pdf_is_read_with_tesseract() -> None:
    extractor = PyMuPDFTextExtractor(
        max_pages=5, min_chars_per_page=10, ocr_engine=TesseractOCREngine()
    )
    document = UploadedDocument(
        filename="scan.pdf", content_type="application/pdf", data=make_scanned_pdf(INVOICE_TEXT)
    )

    content = await extractor.extract(document)

    assert content.pages[0].source is TextSource.OCR
    assert "INV-001" in content.pages[0].text
