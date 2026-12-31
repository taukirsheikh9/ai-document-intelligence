"""OCR abstraction. Engines receive a rendered page image and return plain text, so cloud
OCR services can be added without touching the text extraction logic."""

import logging
import os
from typing import Protocol

import pymupdf

from app.core.config import Settings
from app.core.errors import ConfigurationError
from app.extraction._pymupdf import PYMUPDF_LOCK

logger = logging.getLogger(__name__)


class OCREngine(Protocol):
    name: str

    def recognize(self, image_png: bytes) -> str:
        """Return the text recognised in a PNG image. May raise on engine failure."""
        ...


class TesseractOCREngine:
    """Tesseract OCR via PyMuPDF's built-in integration (needs a local Tesseract install)."""

    name = "tesseract"

    def __init__(self, *, language: str = "eng", tessdata_dir: str | None = None) -> None:
        self._language = language
        self._tessdata = tessdata_dir or self._locate_tessdata()
        if not os.path.isdir(self._tessdata):
            raise ConfigurationError(f"Tesseract tessdata directory not found: {self._tessdata}")

    @staticmethod
    def _locate_tessdata() -> str:
        try:
            tessdata = pymupdf.get_tessdata()
        except RuntimeError as exc:
            raise ConfigurationError(
                "OCR is enabled but Tesseract could not be found. Install Tesseract or set "
                "TESSDATA_DIR."
            ) from exc
        if not tessdata:
            raise ConfigurationError("OCR is enabled but no tessdata directory was found.")
        return tessdata

    def recognize(self, image_png: bytes) -> str:
        with PYMUPDF_LOCK, pymupdf.open(stream=image_png, filetype="png") as image_doc:
            page = image_doc[0]
            # OCR at the image's native resolution to avoid resampling.
            pixel_width = pymupdf.Pixmap(image_png).width
            dpi = max(72, round(72 * pixel_width / page.rect.width))
            textpage = page.get_textpage_ocr(
                language=self._language, dpi=dpi, full=True, tessdata=self._tessdata
            )
            return page.get_text(textpage=textpage, sort=True)


def create_ocr_engine(settings: Settings) -> OCREngine | None:
    """Build the configured OCR engine, or ``None`` when OCR is disabled.

    Raises:
        ConfigurationError: OCR is enabled but the engine cannot be used.
    """
    if not settings.ocr_enabled:
        return None
    engine = TesseractOCREngine(language=settings.ocr_language, tessdata_dir=settings.tessdata_dir)
    logger.info("OCR enabled (engine=%s, language=%s)", engine.name, settings.ocr_language)
    return engine
