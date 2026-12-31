"""Document-specific extraction schemas and the registry mapping types to schemas."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated

from pydantic import Field

from app.schemas.documents.base import BaseDocumentData
from app.schemas.documents.contract import ContractData, ContractParty
from app.schemas.documents.invoice import InvoiceData
from app.schemas.documents.purchase_order import PurchaseOrderData
from app.schemas.documents.receipt import ReceiptData
from app.schemas.documents.shared import LineItem, Party
from app.schemas.enums import DocumentType

ExtractionData = Annotated[
    InvoiceData | ReceiptData | PurchaseOrderData | ContractData,
    Field(discriminator="document_type"),
]
"""Extraction payload of any supported document type, discriminated by ``document_type``."""

DOCUMENT_SCHEMAS: Mapping[DocumentType, type[BaseDocumentData]] = MappingProxyType(
    {
        DocumentType.INVOICE: InvoiceData,
        DocumentType.RECEIPT: ReceiptData,
        DocumentType.PURCHASE_ORDER: PurchaseOrderData,
        DocumentType.CONTRACT: ContractData,
    }
)

SUPPORTED_DOCUMENT_TYPES: frozenset[DocumentType] = frozenset(DOCUMENT_SCHEMAS)

__all__ = [
    "DOCUMENT_SCHEMAS",
    "SUPPORTED_DOCUMENT_TYPES",
    "BaseDocumentData",
    "ContractData",
    "ContractParty",
    "ExtractionData",
    "InvoiceData",
    "LineItem",
    "Party",
    "PurchaseOrderData",
    "ReceiptData",
]
