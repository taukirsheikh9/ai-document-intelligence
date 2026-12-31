import pytest

from app.models.document_content import DocumentContent, PageContent, TextSource
from app.schemas.enums import TextExtractionMethod


def _page(number: int, source: TextSource) -> PageContent:
    image = b"png" if source is TextSource.NONE else None
    return PageContent(number, "text", source, image_png=image)


@pytest.mark.parametrize(
    ("sources", "expected"),
    [
        ([TextSource.NATIVE, TextSource.NATIVE], TextExtractionMethod.NATIVE),
        ([TextSource.OCR], TextExtractionMethod.OCR),
        ([TextSource.NONE], TextExtractionMethod.VISION),
        ([TextSource.NATIVE, TextSource.OCR], TextExtractionMethod.MIXED),
        ([TextSource.NATIVE, TextSource.NONE], TextExtractionMethod.MIXED),
    ],
)
def test_extraction_method(sources: list[TextSource], expected: TextExtractionMethod) -> None:
    content = DocumentContent(
        pages=tuple(_page(number, source) for number, source in enumerate(sources, start=1))
    )

    assert content.extraction_method is expected
    assert content.page_count == len(sources)
    assert content.requires_vision is (TextSource.NONE in sources)


def test_document_requires_pages() -> None:
    with pytest.raises(ValueError):
        DocumentContent(pages=())


def test_page_numbers_are_one_based() -> None:
    with pytest.raises(ValueError):
        PageContent(0, "text", TextSource.NATIVE)


def test_page_without_text_requires_image() -> None:
    with pytest.raises(ValueError):
        PageContent(1, "", TextSource.NONE)
