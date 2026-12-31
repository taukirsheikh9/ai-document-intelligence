"""Purchase order extraction schema."""

from typing import Literal

from pydantic import Field

from app.schemas.common import CurrencyField, DateField, DecimalField, StrField
from app.schemas.documents.base import BaseDocumentData
from app.schemas.documents.shared import LineItem, Party
from app.schemas.enums import DocumentType


class PurchaseOrderData(BaseDocumentData):
    document_type: Literal[DocumentType.PURCHASE_ORDER] = DocumentType.PURCHASE_ORDER

    po_number: StrField = Field(default_factory=StrField, description="Purchase order number.")
    order_date: DateField = Field(default_factory=DateField)
    delivery_date: DateField = Field(
        default_factory=DateField, description="Requested delivery date."
    )

    buyer: Party = Field(default_factory=Party, description="Organisation placing the order.")
    supplier: Party = Field(default_factory=Party, description="Organisation fulfilling it.")
    ship_to_address: StrField = Field(default_factory=StrField)

    currency: CurrencyField = Field(default_factory=CurrencyField)
    subtotal: DecimalField = Field(default_factory=DecimalField, description="Total before tax.")
    tax_amount: DecimalField = Field(default_factory=DecimalField, description="Total tax.")
    total_amount: DecimalField = Field(
        default_factory=DecimalField, description="Total including tax."
    )
    payment_terms: StrField = Field(default_factory=StrField)

    line_items: list[LineItem] = Field(default_factory=list)
