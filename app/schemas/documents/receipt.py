"""Receipt extraction schema."""

from typing import Literal

from pydantic import Field

from app.schemas.common import CurrencyField, DateField, DecimalField, StrField
from app.schemas.documents.base import BaseDocumentData
from app.schemas.documents.shared import LineItem, Party
from app.schemas.enums import DocumentType


class ReceiptData(BaseDocumentData):
    document_type: Literal[DocumentType.RECEIPT] = DocumentType.RECEIPT

    receipt_number: StrField = Field(default_factory=StrField)
    transaction_date: DateField = Field(default_factory=DateField)
    merchant: Party = Field(default_factory=Party, description="Business that was paid.")

    currency: CurrencyField = Field(default_factory=CurrencyField)
    subtotal: DecimalField = Field(default_factory=DecimalField, description="Total before tax.")
    tax_amount: DecimalField = Field(default_factory=DecimalField, description="Total tax.")
    tip_amount: DecimalField = Field(default_factory=DecimalField)
    total_amount: DecimalField = Field(
        default_factory=DecimalField, description="Total paid, including tax and tip."
    )
    payment_method: StrField = Field(
        default_factory=StrField, description="e.g. cash, Visa card."
    )

    line_items: list[LineItem] = Field(default_factory=list)
