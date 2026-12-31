"""Contract extraction schema."""

from typing import Literal

from pydantic import Field

from app.schemas.common import BoolField, CurrencyField, DateField, DecimalField, StrField, StrictModel
from app.schemas.documents.base import BaseDocumentData
from app.schemas.enums import DocumentType


class ContractParty(StrictModel):
    name: StrField = Field(default_factory=StrField)
    role: StrField = Field(default_factory=StrField, description="e.g. supplier, client, lessor.")
    address: StrField = Field(default_factory=StrField)


class ContractData(BaseDocumentData):
    document_type: Literal[DocumentType.CONTRACT] = DocumentType.CONTRACT

    title: StrField = Field(default_factory=StrField)
    parties: list[ContractParty] = Field(default_factory=list)

    effective_date: DateField = Field(default_factory=DateField)
    expiration_date: DateField = Field(
        default_factory=DateField, description="End date, only if a specific date is stated."
    )
    auto_renewal: BoolField = Field(
        default_factory=BoolField, description="Whether the contract renews automatically."
    )
    termination_notice_period: StrField = Field(
        default_factory=StrField, description="e.g. 30 days' written notice."
    )

    contract_value: DecimalField = Field(
        default_factory=DecimalField, description="Total contract value, if stated."
    )
    currency: CurrencyField = Field(default_factory=CurrencyField)
    payment_terms: StrField = Field(default_factory=StrField)
    governing_law: StrField = Field(
        default_factory=StrField, description="Jurisdiction whose law governs the contract."
    )
