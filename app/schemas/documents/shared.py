"""Sub-models shared by several document types."""

from pydantic import Field

from app.schemas.common import DecimalField, StrField, StrictModel


class Party(StrictModel):
    """An organisation or person named on a document (vendor, customer, buyer, ...)."""

    name: StrField = Field(default_factory=StrField)
    address: StrField = Field(default_factory=StrField)
    tax_id: StrField = Field(default_factory=StrField, description="VAT / tax identification no.")


class LineItem(StrictModel):
    description: StrField = Field(default_factory=StrField)
    quantity: DecimalField = Field(default_factory=DecimalField)
    unit_price: DecimalField = Field(default_factory=DecimalField)
    amount: DecimalField = Field(default_factory=DecimalField, description="Line total.")
