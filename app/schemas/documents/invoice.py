"""Invoice extraction schema."""

from typing import Literal

from pydantic import Field

from app.schemas.common import CurrencyField, DateField, DecimalField, StrField
from app.schemas.documents.base import BaseDocumentData
from app.schemas.documents.shared import LineItem, Party
from app.schemas.enums import DocumentType


class InvoiceData(BaseDocumentData):
    document_type: Literal[DocumentType.INVOICE] = DocumentType.INVOICE

    invoice_number: StrField = Field(default_factory=StrField)
    invoice_date: DateField = Field(default_factory=DateField, description="Date of issue.")
    due_date: DateField = Field(default_factory=DateField, description="Payment due date.")
    purchase_order_number: StrField = Field(
        default_factory=StrField, description="Buyer's PO number referenced on the invoice."
    )

    vendor: Party = Field(default_factory=Party, description="Seller issuing the invoice.")
    customer: Party = Field(default_factory=Party, description="Buyer being invoiced.")

    currency: CurrencyField = Field(default_factory=CurrencyField)
    subtotal: DecimalField = Field(default_factory=DecimalField, description="Total before tax.")
    tax_amount: DecimalField = Field(
        default_factory=DecimalField, description="Total tax (e.g. VAT) amount."
    )
    total_amount: DecimalField = Field(
        default_factory=DecimalField, description="Total including tax."
    )
    payment_terms: StrField = Field(default_factory=StrField, description="e.g. Net 30.")

    line_items: list[LineItem] = Field(default_factory=list)
