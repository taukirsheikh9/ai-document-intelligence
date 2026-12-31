"""Generators for real (parsable) test documents, built with PyMuPDF at test time."""

import pymupdf

INVOICE_TEXT = "INVOICE\nInvoice Number: INV-001\nInvoice Date: 2024-03-15\nTotal: 1190.00 EUR"


def make_pdf(*page_texts: str) -> bytes:
    """PDF with a native text layer; an empty string produces a blank page."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=12)
    return doc.tobytes()


def make_encrypted_pdf(text: str = INVOICE_TEXT) -> bytes:
    doc = pymupdf.open(stream=make_pdf(text), filetype="pdf")
    return doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="user-secret", owner_pw="owner-secret"
    )


def render_text_image(text: str, image_format: str = "png") -> bytes:
    """Raster image of ``text`` (no text layer), like a photo or scan."""
    doc = pymupdf.open()
    page = doc.new_page(width=420, height=200)
    page.insert_text((20, 40), text, fontsize=16)
    return page.get_pixmap(dpi=200, alpha=False).tobytes(image_format)


def make_scanned_pdf(*page_texts: str) -> bytes:
    """PDF whose pages contain only an image of the text, i.e. no text layer."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_image(page.rect, stream=render_text_image(text), keep_proportion=True)
    return doc.tobytes()
