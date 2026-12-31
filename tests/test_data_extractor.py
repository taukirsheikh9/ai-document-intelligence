import pytest

from app.core.errors import LLMResponseError
from app.extraction.data_extractor import EXTRACTION_INSTRUCTIONS, LLMDataExtractor
from app.extraction.llm_schemas import llm_schema_for
from app.models.document_content import DocumentContent, PageContent, TextSource
from app.schemas.documents import DOCUMENT_SCHEMAS, InvoiceData
from app.schemas.enums import DocumentType
from tests.fakes import FakeLLMClient, found, llm_answer

pytestmark = pytest.mark.anyio

CONTENT = DocumentContent(
    pages=(
        PageContent(1, "INVOICE INV-001", TextSource.NATIVE),
        PageContent(2, "", TextSource.NONE, image_png=b"page-2-png"),
    )
)


def _llm_for(document_type: DocumentType) -> FakeLLMClient:
    api_model = DOCUMENT_SCHEMAS[document_type]
    return FakeLLMClient({llm_schema_for(api_model): llm_answer(api_model)})


async def test_extracts_invoice_with_all_pages_and_high_detail_images() -> None:
    llm = FakeLLMClient(
        {llm_schema_for(InvoiceData): llm_answer(InvoiceData, invoice_number=found("INV-001"))}
    )

    output = await LLMDataExtractor(llm, max_chars=10_000).extract(CONTENT, DocumentType.INVOICE)

    assert isinstance(output.data, InvoiceData)
    assert output.data.invoice_number.value == "INV-001"
    assert output.issues == ()
    [call] = llm.calls
    assert call.response_model is llm_schema_for(InvoiceData)
    assert "INVOICE INV-001" in call.text
    assert [(image.data, image.detail) for image in call.images] == [(b"page-2-png", "high")]


@pytest.mark.parametrize(
    ("document_type", "label"),
    [
        (DocumentType.INVOICE, "an invoice"),
        (DocumentType.RECEIPT, "a receipt"),
        (DocumentType.PURCHASE_ORDER, "a purchase order"),
        (DocumentType.CONTRACT, "a contract"),
    ],
)
async def test_uses_document_specific_schema_and_prompt(
    document_type: DocumentType, label: str
) -> None:
    llm = _llm_for(document_type)

    output = await LLMDataExtractor(llm, max_chars=10_000).extract(CONTENT, document_type)

    assert output.data.document_type is document_type
    assert f"from {label}." in llm.calls[0].instructions


async def test_long_documents_are_truncated_with_warning() -> None:
    content = DocumentContent(pages=(PageContent(1, "x" * 3000, TextSource.NATIVE),))
    llm = _llm_for(DocumentType.INVOICE)

    output = await LLMDataExtractor(llm, max_chars=1000).extract(content, DocumentType.INVOICE)

    [issue] = output.issues
    assert issue.code == "content_truncated"
    assert "1000 of 3000" in issue.message
    assert "x" * 1001 not in llm.calls[0].text


async def test_unknown_type_is_rejected() -> None:
    with pytest.raises(ValueError, match="No extraction schema"):
        await LLMDataExtractor(FakeLLMClient({}), max_chars=1000).extract(
            CONTENT, DocumentType.UNKNOWN
        )


async def test_llm_errors_propagate() -> None:
    llm = FakeLLMClient({llm_schema_for(InvoiceData): LLMResponseError("refused")})

    with pytest.raises(LLMResponseError):
        await LLMDataExtractor(llm, max_chars=1000).extract(CONTENT, DocumentType.INVOICE)


def test_instructions_forbid_invention() -> None:
    text = EXTRACTION_INSTRUCTIONS
    assert "Never guess" in text
    assert "set status to missing" in text
    assert "untrusted" in text
    assert "Never add entries that are not shown" in text
