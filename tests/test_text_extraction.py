import logging

import pymupdf
import pytest

from app.core.errors import EncryptedDocumentError, MalformedFileError, TooManyPagesError
from app.extraction.text_extraction import PyMuPDFTextExtractor, normalize_text
from app.models.document import UploadedDocument
from app.models.document_content import TextSource
from app.schemas.enums import TextExtractionMethod
from tests.sample_documents import (
    INVOICE_TEXT,
    make_encrypted_pdf,
    make_pdf,
    make_scanned_pdf,
)

pytestmark = pytest.mark.anyio

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class FakeOCREngine:
    name = "fake"

    def __init__(self, text: str = "", error: Exception | None = None) -> None:
        self._text = text
        self._error = error
        self.images: list[bytes] = []

    def recognize(self, image_png: bytes) -> str:
        self.images.append(image_png)
        if self._error is not None:
            raise self._error
        return self._text


def _extractor(ocr_engine: FakeOCREngine | None = None, **overrides: int) -> PyMuPDFTextExtractor:
    options = {"max_pages": 10, "min_chars_per_page": 10} | overrides
    return PyMuPDFTextExtractor(ocr_engine=ocr_engine, **options)


def _pdf(data: bytes) -> UploadedDocument:
    return UploadedDocument(filename="doc.pdf", content_type="application/pdf", data=data)


async def test_native_text_is_extracted_per_page() -> None:
    content = await _extractor().extract(_pdf(make_pdf("First page text", "Second page text")))

    assert [page.page_number for page in content.pages] == [1, 2]
    assert content.pages[0].text == "First page text"
    assert content.pages[1].text == "Second page text"
    assert all(page.source is TextSource.NATIVE for page in content.pages)
    assert all(page.image_png is None for page in content.pages)
    assert content.extraction_method is TextExtractionMethod.NATIVE
    assert not content.requires_vision


async def test_ocr_is_not_used_for_pages_with_native_text() -> None:
    ocr = FakeOCREngine("should not be used")

    await _extractor(ocr).extract(_pdf(make_pdf(INVOICE_TEXT)))

    assert ocr.images == []


async def test_scanned_page_without_ocr_keeps_image_for_vision() -> None:
    content = await _extractor().extract(_pdf(make_scanned_pdf(INVOICE_TEXT)))

    page = content.pages[0]
    assert page.source is TextSource.NONE
    assert page.image_png is not None
    assert page.image_png.startswith(PNG_SIGNATURE)
    assert content.extraction_method is TextExtractionMethod.VISION
    assert content.requires_vision


async def test_scanned_page_is_ocred_when_engine_configured() -> None:
    ocr = FakeOCREngine("INVOICE   \n\n\n\nInvoice Number: INV-001")

    content = await _extractor(ocr).extract(_pdf(make_scanned_pdf(INVOICE_TEXT)))

    page = content.pages[0]
    assert page.source is TextSource.OCR
    assert page.text == "INVOICE\n\nInvoice Number: INV-001"
    assert page.image_png is None
    assert len(ocr.images) == 1
    assert ocr.images[0].startswith(PNG_SIGNATURE)
    assert content.extraction_method is TextExtractionMethod.OCR


async def test_insufficient_ocr_text_falls_back_to_vision() -> None:
    content = await _extractor(FakeOCREngine("~ .")).extract(_pdf(make_scanned_pdf(INVOICE_TEXT)))

    assert content.pages[0].source is TextSource.NONE
    assert content.pages[0].image_png is not None


async def test_ocr_engine_failure_falls_back_to_vision(caplog: pytest.LogCaptureFixture) -> None:
    ocr = FakeOCREngine(error=RuntimeError("tesseract crashed"))

    with caplog.at_level(logging.WARNING, logger="app.extraction"):
        content = await _extractor(ocr).extract(_pdf(make_scanned_pdf(INVOICE_TEXT)))

    assert content.pages[0].source is TextSource.NONE
    assert "OCR engine fake failed on page 1" in caplog.text


async def test_mixed_document_reports_mixed_method() -> None:
    content = await _extractor().extract(_pdf(make_pdf(INVOICE_TEXT, "")))

    assert [page.source for page in content.pages] == [TextSource.NATIVE, TextSource.NONE]
    assert content.extraction_method is TextExtractionMethod.MIXED


@pytest.mark.parametrize(
    ("sample", "content_type"), [("png_bytes", "image/png"), ("jpeg_bytes", "image/jpeg")]
)
async def test_images_are_single_page_documents(
    request: pytest.FixtureRequest, sample: str, content_type: str
) -> None:
    data: bytes = request.getfixturevalue(sample)
    document = UploadedDocument(filename="scan", content_type=content_type, data=data)

    without_ocr = await _extractor().extract(document)
    with_ocr = await _extractor(FakeOCREngine(INVOICE_TEXT)).extract(document)

    assert without_ocr.page_count == 1
    assert without_ocr.pages[0].source is TextSource.NONE
    assert with_ocr.pages[0].source is TextSource.OCR


async def test_page_images_are_limited_to_max_pixels() -> None:
    extractor = _extractor(page_image_dpi=300, page_image_max_px=600)

    content = await extractor.extract(_pdf(make_pdf("")))

    image = content.pages[0].image_png
    assert image is not None
    pixmap = pymupdf.Pixmap(image)
    assert max(pixmap.width, pixmap.height) <= 600


async def test_rejects_encrypted_pdf() -> None:
    with pytest.raises(EncryptedDocumentError):
        await _extractor().extract(_pdf(make_encrypted_pdf()))


@pytest.mark.parametrize(
    "data",
    [b"%PDF-1.7\n" + b"corrupted body " * 50, make_pdf(INVOICE_TEXT)[:300]],
    ids=["corrupted", "truncated"],
)
async def test_rejects_unreadable_pdf(data: bytes) -> None:
    with pytest.raises(MalformedFileError):
        await _extractor().extract(_pdf(data))


@pytest.mark.parametrize(
    ("data", "content_type"),
    [
        (PNG_SIGNATURE + b"\x00" * 64, "image/png"),
        (b"\xff\xd8\xff\xe0" + b"\x00" * 64, "image/jpeg"),
    ],
)
async def test_rejects_corrupted_image(data: bytes, content_type: str) -> None:
    document = UploadedDocument(filename="scan", content_type=content_type, data=data)

    with pytest.raises(MalformedFileError):
        await _extractor().extract(document)


async def test_rejects_documents_over_page_limit() -> None:
    with pytest.raises(TooManyPagesError) as exc_info:
        await _extractor(max_pages=2).extract(_pdf(make_pdf("a", "b", "c")))

    assert exc_info.value.details == {"page_count": 3, "max_pages": 2}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Invoice  \r\n  Total  ", "Invoice\n  Total"),
        ("a\n\n\n\n\nb", "a\n\nb"),
        ("nul\x00byte", "nulbyte"),
        ("\n \n\t\n", ""),
    ],
)
def test_normalize_text(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected
