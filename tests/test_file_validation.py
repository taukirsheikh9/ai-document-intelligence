import pytest

from app.core.errors import (
    EmptyFileError,
    FileTooLargeError,
    MalformedFileError,
    UnsupportedFileTypeError,
)
from app.models.document import UploadedDocument
from app.validation.file_validation import SUPPORTED_CONTENT_TYPES, sanitize_filename, validate_upload

MAX_SIZE = 1024 * 1024


def _validate(
    data: bytes, filename: str | None = "document", content_type: str | None = None
) -> UploadedDocument:
    return validate_upload(
        filename=filename,
        declared_content_type=content_type,
        data=data,
        max_size_bytes=MAX_SIZE,
    )


@pytest.mark.parametrize(
    ("sample", "expected_type"),
    [("pdf_bytes", "application/pdf"), ("png_bytes", "image/png"), ("jpeg_bytes", "image/jpeg")],
)
def test_accepts_supported_types(
    request: pytest.FixtureRequest, sample: str, expected_type: str
) -> None:
    data: bytes = request.getfixturevalue(sample)

    document = _validate(data, filename="scan")

    assert document.content_type == expected_type
    assert document.size_bytes == len(data)


def test_pdf_header_may_follow_leading_bytes(pdf_bytes: bytes) -> None:
    assert _validate(b"\x00" * 16 + pdf_bytes).content_type == "application/pdf"


def test_type_is_detected_from_content_not_from_client_claims(png_bytes: bytes) -> None:
    document = _validate(png_bytes, filename="invoice.pdf", content_type="application/pdf")

    assert document.content_type == "image/png"


def test_rejects_empty_file() -> None:
    with pytest.raises(EmptyFileError):
        _validate(b"", filename="invoice.pdf")


def test_rejects_oversized_file(pdf_bytes: bytes) -> None:
    data = pdf_bytes + b"\x00" * (MAX_SIZE - len(pdf_bytes) + 1)

    with pytest.raises(FileTooLargeError) as exc_info:
        _validate(data)

    assert exc_info.value.details == {"max_size_bytes": MAX_SIZE}


def test_accepts_file_at_exact_size_limit(pdf_bytes: bytes) -> None:
    data = pdf_bytes + b"\x00" * (MAX_SIZE - len(pdf_bytes))

    assert _validate(data).size_bytes == MAX_SIZE


@pytest.mark.parametrize(
    ("filename", "content_type"),
    [
        ("invoice.pdf", None),
        ("INVOICE.PDF", "application/octet-stream"),
        ("receipt.jpg", None),
        ("document", "application/pdf; charset=binary"),
    ],
)
def test_rejects_content_not_matching_claimed_type(
    filename: str, content_type: str | None
) -> None:
    with pytest.raises(MalformedFileError):
        _validate(b"this is plain text, not a document", filename, content_type)


@pytest.mark.parametrize(
    ("data", "filename", "content_type"),
    [
        (b"PK\x03\x04 zip-based docx", "contract.docx", "application/vnd.openxmlformats"),
        (b"plain text", "notes.txt", "text/plain"),
        (b"GIF89a....", "image.gif", "image/gif"),
        (b"no hints at all", None, None),
    ],
)
def test_rejects_unsupported_types(
    data: bytes, filename: str | None, content_type: str | None
) -> None:
    with pytest.raises(UnsupportedFileTypeError) as exc_info:
        _validate(data, filename, content_type)

    assert exc_info.value.details == {"supported_content_types": list(SUPPORTED_CONTENT_TYPES)}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("invoice.pdf", "invoice.pdf"),
        ("../../etc/passwd", "passwd"),
        ("C:\\Users\\me\\invoice.pdf", "invoice.pdf"),
        ("in\x00voice\n.pdf", "invoice.pdf"),
        ("  spaced.pdf  ", "spaced.pdf"),
        (None, "upload"),
        ("", "upload"),
        ("dir/", "upload"),
        ("a" * 300, "a" * 255),
    ],
)
def test_sanitize_filename(raw: str | None, expected: str) -> None:
    assert sanitize_filename(raw) == expected


def test_uploaded_document_repr_hides_content(pdf_bytes: bytes) -> None:
    assert "PDF" not in repr(_validate(pdf_bytes))
