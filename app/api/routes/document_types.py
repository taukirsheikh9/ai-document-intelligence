"""Discovery endpoint for the supported document types."""

from collections.abc import Mapping
from types import MappingProxyType

from fastapi import APIRouter

from app.schemas.documents import SUPPORTED_DOCUMENT_TYPES
from app.schemas.enums import DocumentType
from app.schemas.listing import DocumentTypeInfo
from app.validation.document_validation import REQUIRED_FIELDS

router = APIRouter(prefix="/document-types", tags=["document types"])

DESCRIPTIONS: Mapping[DocumentType, str] = MappingProxyType(
    {
        DocumentType.INVOICE: "Bill issued by a seller requesting payment: parties, dates, "
        "amounts, tax and line items.",
        DocumentType.RECEIPT: "Proof of a completed payment: merchant, date, amounts, tip, "
        "payment method and items.",
        DocumentType.PURCHASE_ORDER: "Order issued by a buyer to a supplier: parties, order and "
        "delivery dates, amounts and line items.",
        DocumentType.CONTRACT: "Agreement between parties: title, parties, term, renewal, "
        "value and governing law.",
    }
)


@router.get(
    "",
    response_model=list[DocumentTypeInfo],
    summary="List supported document types",
)
async def list_document_types() -> list[DocumentTypeInfo]:
    """Document types the service can extract. Documents of any other type are classified as
    ``unknown`` and not extracted. Each type's full field schema is in the OpenAPI document."""
    return [
        DocumentTypeInfo(
            document_type=document_type,
            description=DESCRIPTIONS[document_type],
            required_fields=list(REQUIRED_FIELDS[document_type]),
        )
        for document_type in DocumentType
        if document_type in SUPPORTED_DOCUMENT_TYPES
    ]
