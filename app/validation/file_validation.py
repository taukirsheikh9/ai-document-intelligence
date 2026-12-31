"""Validation of uploaded files: size, type detection by content signature, basic integrity.

The file type is determined from the content (magic bytes), never from the client-supplied
filename or Content-Type, which are only used to produce a more helpful error message.
"""

from dataclasses import dataclass
from pathlib import PurePosixPath

from app.core.errors import (
    EmptyFileError,
    FileTooLargeError,
    MalformedFileError,
    UnsupportedFileTypeError,
)
from app.models.document import UploadedDocument

_MAX_FILENAME_LENGTH = 255
_DEFAULT_FILENAME = "upload"
# PDF spec allows the header to appear anywhere within the first 1024 bytes.
_PDF_HEADER_WINDOW = 1024


@dataclass(frozen=True, slots=True)
class FileTypeSpec:
    content_type: str
    extensions: frozenset[str]
    signature: bytes
    search_window: int = 0
    """0 = signature must be at offset 0; otherwise it may appear within the first N bytes."""

    def matches(self, data: bytes) -> bool:
        if self.search_window:
            return self.signature in data[: self.search_window]
        return data.startswith(self.signature)


SUPPORTED_FILE_TYPES: tuple[FileTypeSpec, ...] = (
    FileTypeSpec("application/pdf", frozenset({".pdf"}), b"%PDF-", _PDF_HEADER_WINDOW),
    FileTypeSpec("image/png", frozenset({".png"}), b"\x89PNG\r\n\x1a\n"),
    FileTypeSpec("image/jpeg", frozenset({".jpg", ".jpeg"}), b"\xff\xd8\xff"),
)

SUPPORTED_CONTENT_TYPES: tuple[str, ...] = tuple(spec.content_type for spec in SUPPORTED_FILE_TYPES)


def sanitize_filename(filename: str | None) -> str:
    """Reduce a client-supplied filename to a safe, display-only base name."""
    if not filename:
        return _DEFAULT_FILENAME
    base_name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    printable = "".join(char for char in base_name if char.isprintable()).strip()
    return printable[:_MAX_FILENAME_LENGTH] or _DEFAULT_FILENAME


def detect_file_type(data: bytes) -> FileTypeSpec | None:
    return next((spec for spec in SUPPORTED_FILE_TYPES if spec.matches(data)), None)


def _claimed_file_type(filename: str, declared_content_type: str | None) -> FileTypeSpec | None:
    extension = PurePosixPath(filename).suffix.lower()
    declared = (declared_content_type or "").split(";", 1)[0].strip().lower()
    return next(
        (
            spec
            for spec in SUPPORTED_FILE_TYPES
            if extension in spec.extensions or declared == spec.content_type
        ),
        None,
    )


def validate_upload(
    *,
    filename: str | None,
    declared_content_type: str | None,
    data: bytes,
    max_size_bytes: int,
) -> UploadedDocument:
    """Validate raw upload bytes and return an :class:`UploadedDocument`.

    Raises:
        EmptyFileError: the file has no content.
        FileTooLargeError: the file exceeds ``max_size_bytes``.
        MalformedFileError: the file claims a supported type but its content does not match.
        UnsupportedFileTypeError: the file is not of a supported type.
    """
    safe_name = sanitize_filename(filename)

    if not data:
        raise EmptyFileError("The uploaded file is empty.")
    if len(data) > max_size_bytes:
        raise FileTooLargeError(
            "The uploaded file exceeds the maximum allowed size.",
            details={"max_size_bytes": max_size_bytes},
        )

    detected = detect_file_type(data)
    if detected is None:
        claimed = _claimed_file_type(safe_name, declared_content_type)
        if claimed is not None:
            raise MalformedFileError(
                f"The file is declared as {claimed.content_type} but its content is not valid "
                "for that format.",
            )
        raise UnsupportedFileTypeError(
            "Unsupported file type.",
            details={"supported_content_types": list(SUPPORTED_CONTENT_TYPES)},
        )

    return UploadedDocument(filename=safe_name, content_type=detected.content_type, data=data)
