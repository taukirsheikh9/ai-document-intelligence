"""Enumerations shared across the API and the processing pipeline."""

from enum import StrEnum


class DocumentType(StrEnum):
    INVOICE = "invoice"
    RECEIPT = "receipt"
    PURCHASE_ORDER = "purchase_order"
    CONTRACT = "contract"
    UNKNOWN = "unknown"


class ProcessingStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class TextExtractionMethod(StrEnum):
    NATIVE = "native"
    """Embedded PDF text layer."""
    OCR = "ocr"
    VISION = "vision"
    """No usable text; page images are read by a vision-capable model."""
    MIXED = "mixed"
    """Different methods were used for different pages."""
