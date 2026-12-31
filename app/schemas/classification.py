"""Document classification result."""

from pydantic import Field

from app.schemas.common import StrictModel
from app.schemas.enums import DocumentType


class ClassificationResult(StrictModel):
    document_type: DocumentType
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str | None = Field(default=None, max_length=1000)
