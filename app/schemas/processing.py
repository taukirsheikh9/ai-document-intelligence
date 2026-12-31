"""Processing result envelope returned by the document endpoints."""

from datetime import datetime
from enum import StrEnum
from typing import Self
from uuid import UUID

from pydantic import Field, model_validator

from app.schemas.classification import ClassificationResult
from app.schemas.common import StrictModel
from app.schemas.documents import ExtractionData
from app.schemas.enums import ProcessingStatus, TextExtractionMethod
from app.schemas.errors import ErrorDetail


class ValidationSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class ValidationIssue(StrictModel):
    field: str | None = Field(default=None, description="Dotted field path, e.g. 'total_amount'.")
    code: str
    severity: ValidationSeverity
    message: str


class DocumentMetadata(StrictModel):
    filename: str
    content_type: str
    size_bytes: int = Field(ge=0)
    page_count: int | None = Field(default=None, ge=0)
    text_extraction_method: TextExtractionMethod | None = None


class DocumentProcessingResult(StrictModel):
    document_id: UUID
    status: ProcessingStatus
    metadata: DocumentMetadata
    classification: ClassificationResult | None = None
    extraction: ExtractionData | None = None
    validation_issues: list[ValidationIssue] = Field(default_factory=list)
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Overall confidence: the lower of the classification confidence and the "
        "mean confidence of extracted values. Null until processed or when nothing was "
        "extracted.",
    )
    needs_review: bool | None = Field(
        default=None,
        description="True when a human should check the result: nothing was extracted, "
        "confidence is below the threshold, or a warning or error was raised.",
    )
    error: ErrorDetail | None = None
    created_at: datetime
    completed_at: datetime | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.status is ProcessingStatus.FAILED and self.error is None:
            raise ValueError("a failed result must include an error")
        if self.status is not ProcessingStatus.FAILED and self.error is not None:
            raise ValueError("only failed results may include an error")
        if (
            self.extraction is not None
            and self.classification is not None
            and self.extraction.document_type != self.classification.document_type
        ):
            raise ValueError("extraction document_type does not match classification")
        return self
