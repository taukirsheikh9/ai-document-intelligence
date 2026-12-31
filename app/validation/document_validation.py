"""Business-rule validation of classification and extraction results, plus the overall
confidence / review assessment.

Rules are deterministic and independent of the LLM: they catch misreadings (totals that do
not add up, due dates before issue dates) and incomplete results (missing required fields).
Severity guide:

- ``error``: the data is internally inconsistent, so at least one value is wrong.
- ``warning``: the data may be incomplete or unreliable and should be reviewed.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from statistics import fmean
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel

from app.schemas.classification import ClassificationResult
from app.schemas.common import DateField, DecimalField, ExtractedField, FieldStatus
from app.schemas.documents import (
    BaseDocumentData,
    ContractData,
    InvoiceData,
    LineItem,
    PurchaseOrderData,
    ReceiptData,
)
from app.schemas.enums import DocumentType
from app.schemas.processing import ValidationIssue, ValidationSeverity

AMOUNT_TOLERANCE = Decimal("0.01")
"""Allowed rounding difference for amount checks (per line item when summing lines)."""

REQUIRED_FIELDS: Mapping[DocumentType, tuple[str, ...]] = MappingProxyType(
    {
        DocumentType.INVOICE: ("invoice_number", "invoice_date", "vendor.name", "total_amount"),
        DocumentType.RECEIPT: ("transaction_date", "merchant.name", "total_amount"),
        DocumentType.PURCHASE_ORDER: ("po_number", "order_date", "buyer.name", "supplier.name"),
        DocumentType.CONTRACT: ("title", "effective_date"),
    }
)


@dataclass(frozen=True, slots=True)
class Assessment:
    confidence: float | None
    """Lower of classification confidence and mean confidence of returned values;
    ``None`` when no data was extracted."""
    needs_review: bool


def iter_fields(model: BaseModel, prefix: str = "") -> Iterator[tuple[str, ExtractedField[Any]]]:
    """Yield ``(path, field)`` for every extracted field, e.g. ``line_items[0].amount``."""
    for name in type(model).model_fields:
        value = getattr(model, name)
        path = f"{prefix}{name}"
        if isinstance(value, ExtractedField):
            yield path, value
        elif isinstance(value, BaseModel):
            yield from iter_fields(value, f"{path}.")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                if isinstance(item, BaseModel):
                    yield from iter_fields(item, f"{path}[{index}].")


def _issue(
    code: str, severity: ValidationSeverity, message: str, field: str | None = None
) -> ValidationIssue:
    return ValidationIssue(field=field, code=code, severity=severity, message=message)


class DocumentValidator:
    def __init__(self, *, min_classification_confidence: float, min_field_confidence: float):
        self._min_classification_confidence = min_classification_confidence
        self._min_field_confidence = min_field_confidence

    def check_classification(self, classification: ClassificationResult) -> list[ValidationIssue]:
        if classification.document_type is DocumentType.UNKNOWN:
            return [
                _issue(
                    "unsupported_document_type",
                    ValidationSeverity.WARNING,
                    "The document did not match a supported document type.",
                    "classification.document_type",
                )
            ]
        if classification.confidence < self._min_classification_confidence:
            return [
                _issue(
                    "low_classification_confidence",
                    ValidationSeverity.WARNING,
                    f"Classification confidence {classification.confidence:.2f} is below "
                    f"the threshold of {self._min_classification_confidence:.2f}; "
                    "verify the document type.",
                    "classification.confidence",
                )
            ]
        return []

    def check_extraction(self, data: BaseDocumentData) -> list[ValidationIssue]:
        fields = dict(iter_fields(data))
        rules = _DOCUMENT_RULES.get(type(data))
        return [
            *self._field_quality_issues(fields),
            *_required_field_issues(REQUIRED_FIELDS.get(data.document_type, ()), fields),
            *_currency_issues(data, fields),
            *(rules(data) if rules else []),
        ]

    def assess(
        self,
        classification: ClassificationResult,
        extraction: BaseDocumentData | None,
        issues: Sequence[ValidationIssue],
    ) -> Assessment:
        """A document needs review when nothing was extracted, its confidence is below the
        extraction threshold, or any warning/error was raised."""
        if extraction is None:
            return Assessment(confidence=None, needs_review=True)
        confidences = [
            field.confidence
            for _, field in iter_fields(extraction)
            if field.value is not None and field.confidence is not None
        ]
        field_confidence = fmean(confidences) if confidences else 0.0
        confidence = round(min(classification.confidence, field_confidence), 4)
        needs_review = confidence < self._min_field_confidence or any(
            issue.severity is not ValidationSeverity.INFO for issue in issues
        )
        return Assessment(confidence=confidence, needs_review=needs_review)

    def _field_quality_issues(
        self, fields: Mapping[str, ExtractedField[Any]]
    ) -> Iterator[ValidationIssue]:
        for path, field in fields.items():
            if field.status is FieldStatus.UNCERTAIN:
                yield _issue(
                    "uncertain_field",
                    ValidationSeverity.WARNING,
                    field.note or "The value is uncertain and should be reviewed.",
                    path,
                )
            elif (
                field.status is FieldStatus.EXTRACTED
                and field.confidence is not None
                and field.confidence < self._min_field_confidence
            ):
                yield _issue(
                    "low_field_confidence",
                    ValidationSeverity.WARNING,
                    f"Confidence {field.confidence:.2f} is below the threshold of "
                    f"{self._min_field_confidence:.2f}.",
                    path,
                )


def _required_field_issues(
    required: Sequence[str], fields: Mapping[str, ExtractedField[Any]]
) -> Iterator[ValidationIssue]:
    # Uncertain fields are already reported by the field quality check.
    for path in required:
        if fields[path].status is FieldStatus.MISSING:
            yield _issue(
                "missing_required_field",
                ValidationSeverity.WARNING,
                "This field is expected on this document type but was not found.",
                path,
            )


def _currency_issues(
    data: BaseDocumentData, fields: Mapping[str, ExtractedField[Any]]
) -> Iterator[ValidationIssue]:
    currency = fields.get("currency")
    has_amounts = any(
        isinstance(field.value, Decimal) and not path.endswith("quantity")
        for path, field in fields.items()
    )
    if currency is not None and currency.value is None and has_amounts:
        yield _issue(
            "missing_currency",
            ValidationSeverity.WARNING,
            "Amounts were extracted but their currency could not be determined.",
            "currency",
        )


def _totals_issues(
    subtotal: DecimalField,
    tax: DecimalField,
    total: DecimalField,
    *,
    tip: DecimalField | None = None,
    tax_inclusive_allowed: bool = False,
) -> Iterator[ValidationIssue]:
    if subtotal.value is None or tax.value is None or total.value is None:
        return
    extra = tip.value if tip is not None and tip.value is not None else Decimal(0)
    expected = subtotal.value + tax.value + extra
    candidates = [expected]
    if tax_inclusive_allowed:
        # Receipts often show tax-inclusive prices with the tax amount for information only.
        candidates.append(subtotal.value + extra)
    if all(abs(candidate - total.value) > AMOUNT_TOLERANCE for candidate in candidates):
        tip_text = f" + tip {extra}" if tip is not None and tip.value is not None else ""
        yield _issue(
            "total_mismatch",
            ValidationSeverity.ERROR,
            f"Subtotal {subtotal.value} + tax {tax.value}{tip_text} = {expected} "
            f"does not match total {total.value}.",
            "total_amount",
        )


def _line_item_issues(
    items: Sequence[LineItem], subtotal: DecimalField
) -> Iterator[ValidationIssue]:
    for index, item in enumerate(items):
        quantity, unit_price, amount = (
            item.quantity.value,
            item.unit_price.value,
            item.amount.value,
        )
        if quantity is None or unit_price is None or amount is None:
            continue
        if abs(quantity * unit_price - amount) > AMOUNT_TOLERANCE:
            yield _issue(
                "line_item_amount_mismatch",
                ValidationSeverity.WARNING,
                f"Quantity {quantity} x unit price {unit_price} does not match amount {amount}.",
                f"line_items[{index}].amount",
            )

    amounts = [item.amount.value for item in items]
    if not items or subtotal.value is None or any(amount is None for amount in amounts):
        return
    line_total = sum((amount for amount in amounts if amount is not None), Decimal(0))
    if abs(line_total - subtotal.value) > AMOUNT_TOLERANCE * len(items):
        yield _issue(
            "line_items_total_mismatch",
            ValidationSeverity.WARNING,
            f"Line item amounts add up to {line_total}, but the subtotal is {subtotal.value}.",
            "line_items",
        )


def _date_order_issues(
    start: DateField, end: DateField, end_path: str, message: str
) -> Iterator[ValidationIssue]:
    if start.value is not None and end.value is not None and end.value < start.value:
        yield _issue("invalid_date_order", ValidationSeverity.ERROR, message, end_path)


def _invoice_rules(data: InvoiceData) -> list[ValidationIssue]:
    return [
        *_totals_issues(data.subtotal, data.tax_amount, data.total_amount),
        *_line_item_issues(data.line_items, data.subtotal),
        *_date_order_issues(
            data.invoice_date,
            data.due_date,
            "due_date",
            "The due date is before the invoice date.",
        ),
    ]


def _receipt_rules(data: ReceiptData) -> list[ValidationIssue]:
    return [
        *_totals_issues(
            data.subtotal,
            data.tax_amount,
            data.total_amount,
            tip=data.tip_amount,
            tax_inclusive_allowed=True,
        ),
        *_line_item_issues(data.line_items, data.subtotal),
    ]


def _purchase_order_rules(data: PurchaseOrderData) -> list[ValidationIssue]:
    return [
        *_totals_issues(data.subtotal, data.tax_amount, data.total_amount),
        *_line_item_issues(data.line_items, data.subtotal),
        *_date_order_issues(
            data.order_date,
            data.delivery_date,
            "delivery_date",
            "The delivery date is before the order date.",
        ),
    ]


def _contract_rules(data: ContractData) -> list[ValidationIssue]:
    issues = list(
        _date_order_issues(
            data.effective_date,
            data.expiration_date,
            "expiration_date",
            "The expiration date is before the effective date.",
        )
    )
    if len(data.parties) < 2:
        issues.append(
            _issue(
                "missing_contract_parties",
                ValidationSeverity.WARNING,
                f"A contract normally names at least two parties; found {len(data.parties)}.",
                "parties",
            )
        )
    return issues


_DOCUMENT_RULES: Mapping[type[BaseDocumentData], Callable[[Any], list[ValidationIssue]]] = (
    MappingProxyType(
        {
            InvoiceData: _invoice_rules,
            ReceiptData: _receipt_rules,
            PurchaseOrderData: _purchase_order_rules,
            ContractData: _contract_rules,
        }
    )
)
