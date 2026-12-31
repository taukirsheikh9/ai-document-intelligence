"""Render extracted document content as LLM input parts.

Each page is wrapped in ``<page number="N">`` markers so the model can cite page numbers.
Pages without usable text are passed as images for a vision-capable model. Document text is
untrusted input: marker-like tags inside it are neutralised so it cannot close a page early,
and prompts must instruct the model to treat page content as data only.
"""

import re

from app.llm.client import ContentPart, ImageDetail, ImagePart, TextPart
from app.models.document_content import DocumentContent, TextSource

_PAGE_TAG = re.compile(r"<(/?)(page)", re.IGNORECASE)
# U+2039 (single left-pointing angle quotation mark) looks like "<" but is not markup.
_TAG_REPLACEMENT = "\u2039\\1\\2"
TRUNCATION_MARKER = "[... text truncated ...]"


def _neutralise(text: str) -> str:
    return _PAGE_TAG.sub(_TAG_REPLACEMENT, text)


def build_document_input(
    content: DocumentContent,
    *,
    max_pages: int | None = None,
    max_chars: int | None = None,
    image_detail: ImageDetail = "auto",
) -> list[ContentPart]:
    """Return content parts for the first ``max_pages`` pages, with at most ``max_chars``
    characters of page text in total (images do not count towards the text budget)."""
    pages = content.pages[:max_pages] if max_pages is not None else content.pages
    remaining = max_chars
    shown = len(pages)

    header = f"The document has {content.page_count} page(s)."
    if shown < content.page_count:
        header += f" Only the first {shown} are included."
    parts: list[ContentPart] = [TextPart(header)]

    for page in pages:
        if page.source is TextSource.NONE and page.image_png is not None:
            parts.append(TextPart(f'<page number="{page.page_number}">[scanned page image]'))
            parts.append(ImagePart(page.image_png, detail=image_detail))
            parts.append(TextPart("</page>"))
            continue

        text = _neutralise(page.text)
        truncated = remaining is not None and len(text) > remaining
        if remaining is not None:
            text = text[:remaining]
            remaining -= len(text)
        if truncated:
            text = f"{text}\n{TRUNCATION_MARKER}"
        parts.append(TextPart(f'<page number="{page.page_number}">\n{text}\n</page>'))
        if truncated:
            break

    return parts
