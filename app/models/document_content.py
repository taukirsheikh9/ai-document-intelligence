"""Page-level content extracted from a document, input to classification and extraction."""

from dataclasses import dataclass, field
from enum import StrEnum

from app.schemas.enums import TextExtractionMethod


class TextSource(StrEnum):
    NATIVE = "native"
    """Text taken from the embedded PDF text layer."""
    OCR = "ocr"
    """Text recognised by the OCR engine."""
    NONE = "none"
    """No usable text; ``image_png`` must be read visually."""


_METHOD_BY_SOURCE = {
    TextSource.NATIVE: TextExtractionMethod.NATIVE,
    TextSource.OCR: TextExtractionMethod.OCR,
    TextSource.NONE: TextExtractionMethod.VISION,
}


@dataclass(frozen=True, slots=True)
class PageContent:
    page_number: int
    """1-based page number."""
    text: str
    source: TextSource
    image_png: bytes | None = field(default=None, repr=False)
    """Rendered page, present only when the page has no usable text."""

    def __post_init__(self) -> None:
        if self.page_number < 1:
            raise ValueError("page_number must be >= 1")
        if self.source is TextSource.NONE and self.image_png is None:
            raise ValueError("pages without usable text must include a rendered image")


@dataclass(frozen=True, slots=True)
class DocumentContent:
    pages: tuple[PageContent, ...]

    def __post_init__(self) -> None:
        if not self.pages:
            raise ValueError("a document must contain at least one page")

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def requires_vision(self) -> bool:
        return any(page.source is TextSource.NONE for page in self.pages)

    @property
    def extraction_method(self) -> TextExtractionMethod:
        methods = {_METHOD_BY_SOURCE[page.source] for page in self.pages}
        return methods.pop() if len(methods) == 1 else TextExtractionMethod.MIXED
