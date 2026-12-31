from datetime import date
from decimal import Decimal
from typing import Any

import pytest

from app.schemas.classification import ClassificationResult
from app.schemas.common import (
    BoolField,
    CurrencyField,
    DateField,
    DecimalField,
    StrField,
)
from app.schemas.documents import (
    DOCUMENT_SCHEMAS,
    ContractData,
    ContractParty,
    InvoiceData,
    LineItem,
    Party,
    PurchaseOrderData,
    ReceiptData,
)
from app.schemas.enums import DocumentType
from app.schemas.processing import ValidationIssue, ValidationSeverity
from app.validation.document_validation import REQUIRED_FIELDS, DocumentValidator, iter_fields

VALIDATOR = DocumentValidator(min_classification_confidence=0.6, min_field_confidence=0.7)
INVOICE = ClassificationResult(document_type=DocumentType.INVOICE, confidence=0.95)


def _str(value: str, confidence: float = 0.9) -> StrField:
    return StrField.extracted(value, confidence=confidence)


def _date(value: str, confidence: float = 0.9) -> DateField:
    return DateField.extracted(date.fromisoformat(value), confidence=confidence)


def _amount(value: str, confidence: float = 0.9) -> DecimalField:
    return DecimalField.extracted(Decimal(value), confidence=confidence)


def _line(quantity: str | None, unit_price: str | None, amount: str | None) -> LineItem:
    return LineItem(
        quantity=_amount(quantity) if quantity else DecimalField(),
        unit_price=_amount(unit_price) if unit_price else DecimalField(),
        amount=_amount(amount) if amount else DecimalField(),
    )


def _invoice(**overrides: Any) -> InvoiceData:
    fields: dict[str, Any] = {
        "invoice_number": _str("INV-001"),
        "invoice_date": _date("2024-03-15"),
        "due_date": _date("2024-04-14"),
        "vendor": Party(name=_str("ACME GmbH")),
        "currency": CurrencyField.extracted("EUR", confidence=0.9),
        "subtotal": _amount("1000.00"),
        "tax_amount": _amount("190.00"),
        "total_amount": _amount("1190.00"),
        "line_items": [_line("2", "300.00", "600.00"), _line("4", "100.00", "400.00")],
    }
    return InvoiceData(**{**fields, **overrides})


def _receipt(**overrides: Any) -> ReceiptData:
    fields: dict[str, Any] = {
        "transaction_date": _date("2024-03-15"),
        "merchant": Party(name=_str("Corner Cafe")),
        "currency": CurrencyField.extracted("USD", confidence=0.9),
        "total_amount": _amount("13.00"),
    }
    return ReceiptData(**{**fields, **overrides})


def _purchase_order(**overrides: Any) -> PurchaseOrderData:
    fields: dict[str, Any] = {
        "po_number": _str("PO-7"),
        "order_date": _date("2024-03-01"),
        "buyer": Party(name=_str("Buyer Ltd")),
        "supplier": Party(name=_str("Supplier AG")),
    }
    return PurchaseOrderData(**{**fields, **overrides})


def _contract(**overrides: Any) -> ContractData:
    fields: dict[str, Any] = {
        "title": _str("Service Agreement"),
        "effective_date": _date("2024-01-01"),
        "parties": [ContractParty(name=_str("A Corp")), ContractParty(name=_str("B Corp"))],
    }
    return ContractData(**{**fields, **overrides})


def _codes(issues: list[ValidationIssue]) -> list[tuple[str, str | None]]:
    return [(issue.code, issue.field) for issue in issues]


# --- structure ------------------------------------------------------------------------


@pytest.mark.parametrize("document_type", list(REQUIRED_FIELDS))
def test_required_fields_exist_in_schema(document_type: DocumentType) -> None:
    paths = dict(iter_fields(DOCUMENT_SCHEMAS[document_type]()))

    assert set(REQUIRED_FIELDS[document_type]) <= set(paths)


def test_every_supported_type_has_required_fields() -> None:
    assert set(REQUIRED_FIELDS) == set(DOCUMENT_SCHEMAS)


def test_iter_fields_walks_nested_models_and_lists() -> None:
    paths = [path for path, _ in iter_fields(_invoice())]

    assert "invoice_number" in paths
    assert "vendor.name" in paths
    assert "line_items[0].amount" in paths
    assert "line_items[1].quantity" in paths
    assert "document_type" not in paths


@pytest.mark.parametrize(
    "data",
    [_invoice(), _receipt(), _purchase_order(), _contract()],
    ids=lambda d: d.document_type.value,
)
def test_clean_document_has_no_issues(data: Any) -> None:
    assert VALIDATOR.check_extraction(data) == []


# --- classification ---------------------------------------------------------------------


def test_unknown_type_is_reported() -> None:
    issues = VALIDATOR.check_classification(
        ClassificationResult(document_type=DocumentType.UNKNOWN, confidence=0.99)
    )

    assert _codes(issues) == [("unsupported_document_type", "classification.document_type")]
    assert issues[0].severity is ValidationSeverity.WARNING


@pytest.mark.parametrize(("confidence", "expected"), [(0.59, 1), (0.6, 0), (0.95, 0)])
def test_low_classification_confidence(confidence: float, expected: int) -> None:
    issues = VALIDATOR.check_classification(
        ClassificationResult(document_type=DocumentType.INVOICE, confidence=confidence)
    )

    assert _codes(issues) == [("low_classification_confidence", "classification.confidence")][
        :expected
    ]


# --- field quality ---------------------------------------------------------------------


def test_uncertain_field_is_reported_with_its_note() -> None:
    data = _invoice(invoice_number=StrField.uncertain("INV-0O1", note="O or 0?"))

    [issue] = VALIDATOR.check_extraction(data)

    assert _codes([issue]) == [("uncertain_field", "invoice_number")]
    assert issue.message == "O or 0?"
    assert issue.severity is ValidationSeverity.WARNING


def test_uncertain_field_without_note_gets_default_message() -> None:
    [issue] = VALIDATOR.check_extraction(_invoice(payment_terms=StrField.uncertain()))

    assert issue.code == "uncertain_field"
    assert issue.message


@pytest.mark.parametrize(("confidence", "expected"), [(0.69, 1), (0.7, 0)])
def test_low_field_confidence(confidence: float, expected: int) -> None:
    issues = VALIDATOR.check_extraction(_invoice(invoice_number=_str("INV-001", confidence)))

    assert _codes(issues) == [("low_field_confidence", "invoice_number")][:expected]


def test_nested_field_paths_are_reported() -> None:
    data = _invoice(line_items=[_line("2", "500.00", "1000.00")])
    data.line_items[0].description = StrField.uncertain(note="Smudged.")

    assert _codes(VALIDATOR.check_extraction(data)) == [
        ("uncertain_field", "line_items[0].description")
    ]


# --- required fields and currency ------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "path"),
    [
        (_invoice(vendor=Party()), "vendor.name"),
        (_invoice(invoice_date=DateField.missing()), "invoice_date"),
        (_receipt(merchant=Party()), "merchant.name"),
        (_purchase_order(supplier=Party()), "supplier.name"),
        (_contract(title=StrField.missing()), "title"),
    ],
)
def test_missing_required_field(data: Any, path: str) -> None:
    assert _codes(VALIDATOR.check_extraction(data)) == [("missing_required_field", path)]


def test_uncertain_required_field_is_not_also_reported_missing() -> None:
    issues = VALIDATOR.check_extraction(_invoice(invoice_number=StrField.uncertain()))

    assert _codes(issues) == [("uncertain_field", "invoice_number")]


def test_amounts_without_currency_are_reported() -> None:
    issues = VALIDATOR.check_extraction(_invoice(currency=CurrencyField.missing()))

    assert _codes(issues) == [("missing_currency", "currency")]


def test_currency_not_required_without_amounts() -> None:
    data = _contract(currency=CurrencyField.missing(), auto_renewal=BoolField.extracted(True))

    assert VALIDATOR.check_extraction(data) == []


def test_quantities_alone_do_not_require_currency() -> None:
    data = _purchase_order(line_items=[_line("3", None, None)])

    assert VALIDATOR.check_extraction(data) == []


# --- totals ----------------------------------------------------------------------------


@pytest.mark.parametrize(("total", "expected"), [("1190.01", 0), ("1189.99", 0), ("1190.02", 1)])
def test_total_tolerance(total: str, expected: int) -> None:
    issues = VALIDATOR.check_extraction(_invoice(total_amount=_amount(total)))

    assert _codes(issues) == [("total_mismatch", "total_amount")][:expected]


def test_total_mismatch_is_an_error_with_explanation() -> None:
    [issue] = VALIDATOR.check_extraction(_invoice(total_amount=_amount("1290.00")))

    assert issue.severity is ValidationSeverity.ERROR
    assert "1190.00" in issue.message
    assert "1290.00" in issue.message


@pytest.mark.parametrize("missing", ["subtotal", "tax_amount"])
def test_totals_check_skipped_when_incomplete(missing: str) -> None:
    data = _invoice(total_amount=_amount("5.00"), line_items=[], **{missing: DecimalField()})

    assert VALIDATOR.check_extraction(data) == []


def test_purchase_order_total_mismatch() -> None:
    data = _purchase_order(
        currency=CurrencyField.extracted("EUR"),
        subtotal=_amount("100"),
        tax_amount=_amount("20"),
        total_amount=_amount("100"),
    )

    assert _codes(VALIDATOR.check_extraction(data)) == [("total_mismatch", "total_amount")]


@pytest.mark.parametrize(
    ("tip", "total", "expected"),
    [
        ("2.00", "13.00", 0),  # subtotal + tax + tip
        (None, "11.00", 0),  # subtotal + tax
        (None, "10.00", 0),  # tax-inclusive prices
        ("2.00", "12.00", 0),  # tax-inclusive prices + tip
        ("2.00", "11.00", 1),
        (None, "12.00", 1),
    ],
)
def test_receipt_totals(tip: str | None, total: str, expected: int) -> None:
    data = _receipt(
        subtotal=_amount("10.00"),
        tax_amount=_amount("1.00"),
        tip_amount=_amount(tip) if tip else DecimalField(),
        total_amount=_amount(total),
    )

    assert _codes(VALIDATOR.check_extraction(data)) == [("total_mismatch", "total_amount")][
        :expected
    ]


# --- line items ------------------------------------------------------------------------


@pytest.mark.parametrize(("amount", "expected"), [("600.01", 0), ("600.02", 1)])
def test_line_item_amount_tolerance(amount: str, expected: int) -> None:
    data = _invoice(
        subtotal=_amount(str(Decimal(amount) + 400)),
        total_amount=_amount(str(Decimal(amount) + 590)),
        line_items=[_line("2", "300.00", amount), _line("4", "100.00", "400.00")],
    )

    issues = VALIDATOR.check_extraction(data)

    assert _codes(issues) == [("line_item_amount_mismatch", "line_items[0].amount")][:expected]
    assert all(issue.severity is ValidationSeverity.WARNING for issue in issues)


def test_line_item_check_skipped_when_incomplete() -> None:
    data = _invoice(line_items=[_line(None, "300.00", "600.00"), _line("4", None, "400.00")])

    assert VALIDATOR.check_extraction(data) == []


@pytest.mark.parametrize(("subtotal", "expected"), [("90.03", 0), ("89.97", 0), ("90.04", 1)])
def test_line_items_sum_tolerance_scales_with_item_count(subtotal: str, expected: int) -> None:
    data = _invoice(
        subtotal=_amount(subtotal),
        tax_amount=_amount("0"),
        total_amount=_amount(subtotal),
        line_items=[_line(None, None, "30.00")] * 3,
    )

    expected_issues = [("line_items_total_mismatch", "line_items")][:expected]
    assert _codes(VALIDATOR.check_extraction(data)) == expected_issues


def test_line_items_sum_skipped_when_an_amount_is_missing() -> None:
    data = _invoice(line_items=[_line(None, None, "600.00"), _line(None, None, None)])

    assert VALIDATOR.check_extraction(data) == []


def test_line_items_sum_skipped_without_subtotal() -> None:
    data = _invoice(
        subtotal=DecimalField(), line_items=[_line(None, None, "1.00")], total_amount=_amount("5")
    )

    assert VALIDATOR.check_extraction(data) == []


# --- dates and parties -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "path"),
    [
        (_invoice(due_date=_date("2024-03-14")), "due_date"),
        (_purchase_order(delivery_date=_date("2024-02-29")), "delivery_date"),
        (_contract(expiration_date=_date("2023-12-31")), "expiration_date"),
    ],
)
def test_end_date_before_start_date_is_an_error(data: Any, path: str) -> None:
    [issue] = VALIDATOR.check_extraction(data)

    assert _codes([issue]) == [("invalid_date_order", path)]
    assert issue.severity is ValidationSeverity.ERROR


def test_same_day_dates_are_valid() -> None:
    assert VALIDATOR.check_extraction(_invoice(due_date=_date("2024-03-15"))) == []


def test_date_order_skipped_when_a_date_is_missing() -> None:
    data = _invoice(
        invoice_date=DateField.uncertain(note="Illegible."), due_date=_date("2000-01-01")
    )

    assert _codes(VALIDATOR.check_extraction(data)) == [("uncertain_field", "invoice_date")]


@pytest.mark.parametrize("count", [0, 1])
def test_contract_needs_two_parties(count: int) -> None:
    data = _contract(parties=[ContractParty(name=_str("A Corp"))] * count)

    assert _codes(VALIDATOR.check_extraction(data)) == [("missing_contract_parties", "parties")]


# --- assessment ------------------------------------------------------------------------


def test_assessment_without_extraction_needs_review() -> None:
    assessment = VALIDATOR.assess(INVOICE, None, [])

    assert assessment.confidence is None
    assert assessment.needs_review is True


def test_confidence_is_mean_of_returned_values_capped_by_classification() -> None:
    data = InvoiceData(
        invoice_number=_str("INV-001", 0.8),
        total_amount=_amount("10", 0.9),
        invoice_date=DateField.uncertain(date(2024, 1, 1), confidence=0.4),
        due_date=DateField(confidence=0.99),  # missing values are ignored
    )

    assert VALIDATOR.assess(INVOICE, data, []).confidence == pytest.approx(0.7)
    low = ClassificationResult(document_type=DocumentType.INVOICE, confidence=0.5)
    assert VALIDATOR.assess(low, data, []).confidence == 0.5


def test_confidence_is_zero_when_nothing_was_found() -> None:
    assessment = VALIDATOR.assess(INVOICE, InvoiceData(), [])

    assert assessment.confidence == 0.0
    assert assessment.needs_review is True


def test_confidence_is_rounded() -> None:
    data = InvoiceData(invoice_number=_str("A", 0.9), invoice_date=_date("2024-01-01", 0.85))
    data.vendor.name = _str("B", 0.8)

    assert VALIDATOR.assess(INVOICE, data, []).confidence == 0.85
    data.vendor.name = _str("B", 0.81)
    assert VALIDATOR.assess(INVOICE, data, []).confidence == 0.8533


@pytest.mark.parametrize(
    ("field_confidence", "severity", "needs_review"),
    [
        (0.9, None, False),
        (0.9, ValidationSeverity.INFO, False),
        (0.9, ValidationSeverity.WARNING, True),
        (0.9, ValidationSeverity.ERROR, True),
        (0.7, None, False),
        (0.69, None, True),
    ],
)
def test_needs_review(
    field_confidence: float, severity: ValidationSeverity | None, needs_review: bool
) -> None:
    data = InvoiceData(invoice_number=_str("INV-001", field_confidence))
    issues = [] if severity is None else [ValidationIssue(code="x", severity=severity, message="m")]

    assert VALIDATOR.assess(INVOICE, data, issues).needs_review is needs_review
