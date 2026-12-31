"""Response models for listing documents and describing supported document types."""

from datetime import datetime
from typing import Self
from uuid import UUID

from pydantic import Field

from app.schemas.common import StrictModel
from app.schemas.enums import DocumentType, ProcessingStatus
from app.schemas.processing import DocumentProcessingResult


class DocumentSummary(StrictModel):
    """Compact view of a processing result; fetch the document for the extracted data."""

    document_id: UUID
    status: ProcessingStatus
    filename: str
    document_type: DocumentType | None = Field(description="Null until classified.")
    confidence: float | None = Field(ge=0.0, le=1.0)
    needs_review: bool | None
    created_at: datetime
    completed_at: datetime | None

    @classmethod
    def from_result(cls, result: DocumentProcessingResult) -> Self:
        return cls(
            document_id=result.document_id,
            status=result.status,
            filename=result.metadata.filename,
            document_type=result.classification.document_type if result.classification else None,
            confidence=result.confidence,
            needs_review=result.needs_review,
            created_at=result.created_at,
            completed_at=result.completed_at,
        )


class DocumentList(StrictModel):
    items: list[DocumentSummary] = Field(description="Newest first.")
    total: int = Field(ge=0, description="Number of documents matching the filters.")
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


class DocumentTypeInfo(StrictModel):
    document_type: DocumentType
    description: str
    required_fields: list[str] = Field(
        description="Field paths reported as 'missing_required_field' when not found."
    )
