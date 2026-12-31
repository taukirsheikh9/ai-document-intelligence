"""Page-level text extraction from PDFs and images.

For each page:
1. use the embedded text layer if it contains enough text (``native``);
2. otherwise, if an OCR engine is configured, OCR a rendering of the page (``ocr``);
3. otherwise keep a rendered page image for a vision-capable model (``none``).
"""

import asyncio
import logging
import re
from typing import Protocol

import pymupdf

from app.core.errors import EncryptedDocumentError, MalformedFileError, TooManyPagesError
from app.extraction._pymupdf import PYMUPDF_LOCK
from app.extraction.ocr import OCREngine
from app.models.document import UploadedDocument
from app.models.document_content import DocumentContent, PageContent, TextSource

logger = logging.getLogger(__name__)

_PYMUPDF_FILETYPES = {"application/pdf": "pdf", "image/png": "png", "image/jpeg": "jpeg"}
_OCR_MAX_PX = 6000
_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")


class TextExtractor(Protocol):
    async def extract(self, document: UploadedDocument) -> DocumentContent: ...


def normalize_text(text: str) -> str:
    """Normalise line endings, strip trailing whitespace and collapse runs of blank lines."""
    lines = (line.rstrip() for line in text.replace("\x00", "").splitlines())
    return _EXCESS_BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def _count_text_chars(text: str) -> int:
    return sum(1 for char in text if not char.isspace())


def _render_png(page: pymupdf.Page, dpi: int, max_px: int) -> bytes:
    zoom = dpi / 72
    longest_side = max(page.rect.width, page.rect.height) * zoom
    if longest_side > max_px:
        zoom *= max_px / longest_side
    try:
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    except Exception as exc:
        raise MalformedFileError(
            f"Page {page.number + 1} could not be rendered; the file may be corrupted."
        ) from exc
    return pixmap.tobytes("png")


class PyMuPDFTextExtractor:
    def __init__(
        self,
        *,
        max_pages: int,
        min_chars_per_page: int,
        ocr_engine: OCREngine | None = None,
        ocr_dpi: int = 300,
        page_image_dpi: int = 150,
        page_image_max_px: int = 2048,
    ) -> None:
        self._max_pages = max_pages
        self._min_chars_per_page = min_chars_per_page
        self._ocr_engine = ocr_engine
        self._ocr_dpi = ocr_dpi
        self._page_image_dpi = page_image_dpi
        self._page_image_max_px = page_image_max_px

    async def extract(self, document: UploadedDocument) -> DocumentContent:
        """Extract page content in a worker thread (parsing and OCR are CPU-bound).

        Raises:
            MalformedFileError: the file cannot be parsed or rendered.
            EncryptedDocumentError: the document requires a password.
            TooManyPagesError: the document exceeds the configured page limit.
        """
        return await asyncio.to_thread(self._extract, document)

    def _extract(self, document: UploadedDocument) -> DocumentContent:
        with PYMUPDF_LOCK, self._open(document) as pdf:
            self._check_document(pdf)
            pages = tuple(self._extract_page(pdf, index) for index in range(pdf.page_count))
        return DocumentContent(pages=pages)

    @staticmethod
    def _open(document: UploadedDocument) -> pymupdf.Document:
        try:
            return pymupdf.open(
                stream=document.data, filetype=_PYMUPDF_FILETYPES[document.content_type]
            )
        except Exception as exc:
            raise MalformedFileError(
                "The file could not be opened; it may be corrupted or truncated."
            ) from exc

    def _check_document(self, pdf: pymupdf.Document) -> None:
        if pdf.needs_pass:
            raise EncryptedDocumentError("The document is password-protected.")
        if pdf.page_count == 0:
            raise MalformedFileError("The document contains no pages.")
        if pdf.page_count > self._max_pages:
            raise TooManyPagesError(
                "The document exceeds the maximum number of pages.",
                details={"page_count": pdf.page_count, "max_pages": self._max_pages},
            )

    def _extract_page(self, pdf: pymupdf.Document, index: int) -> PageContent:
        page_number = index + 1
        try:
            # Pages (and image data) are decoded lazily, so corruption can surface here.
            page = pdf.load_page(index)
            native_text = normalize_text(page.get_text("text", sort=True))
        except Exception as exc:
            raise MalformedFileError(
                f"Page {page_number} could not be read; the file may be corrupted."
            ) from exc

        if self._has_enough_text(native_text):
            return PageContent(page_number, native_text, TextSource.NATIVE)

        if self._ocr_engine is not None:
            ocr_text = self._run_ocr(self._ocr_engine, page)
            if self._has_enough_text(ocr_text):
                return PageContent(page_number, ocr_text, TextSource.OCR)

        image = _render_png(page, self._page_image_dpi, self._page_image_max_px)
        return PageContent(page_number, native_text, TextSource.NONE, image_png=image)

    def _run_ocr(self, engine: OCREngine, page: pymupdf.Page) -> str:
        image = _render_png(page, self._ocr_dpi, _OCR_MAX_PX)
        try:
            return normalize_text(engine.recognize(image))
        except Exception:
            # OCR is best-effort: the page falls back to vision instead of failing the document.
            logger.warning(
                "OCR engine %s failed on page %d", engine.name, page.number + 1, exc_info=True
            )
            return ""

    def _has_enough_text(self, text: str) -> bool:
        return _count_text_chars(text) >= self._min_chars_per_page
