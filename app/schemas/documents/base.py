"""Base class for document-specific extraction schemas."""

from app.schemas.common import StrictModel
from app.schemas.enums import DocumentType


class BaseDocumentData(StrictModel):
    """Subclasses narrow ``document_type`` to a ``Literal`` so it can act as a discriminator."""

    document_type: DocumentType
