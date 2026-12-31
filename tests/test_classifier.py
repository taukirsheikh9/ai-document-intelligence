import pytest

from app.classification.classifier import (
    CLASSIFICATION_INSTRUCTIONS,
    LLMClassification,
    LLMDocumentClassifier,
)
from app.core.errors import LLMUnavailableError
from app.models.document_content import DocumentContent, PageContent, TextSource
from app.schemas.classification import ClassificationResult
from app.schemas.enums import DocumentType
from tests.fakes import FakeLLMClient

pytestmark = pytest.mark.anyio

CONTENT = DocumentContent(
    pages=(
        PageContent(1, "PURCHASE ORDER PO-77", TextSource.NATIVE),
        PageContent(2, "", TextSource.NONE, image_png=b"page-2-png"),
        PageContent(3, "Terms and conditions", TextSource.OCR),
    )
)


def _answer(rationale: str = "Titled PURCHASE ORDER.") -> LLMClassification:
    return LLMClassification(
        rationale=rationale, document_type=DocumentType.PURCHASE_ORDER, confidence=0.88
    )


def _classifier(llm: FakeLLMClient, max_pages: int = 2) -> LLMDocumentClassifier:
    return LLMDocumentClassifier(llm, max_pages=max_pages, max_chars=1000)


async def test_returns_model_classification() -> None:
    llm = FakeLLMClient({LLMClassification: _answer("  Titled PURCHASE ORDER.  ")})

    result = await _classifier(llm).classify(CONTENT)

    assert result == ClassificationResult(
        document_type=DocumentType.PURCHASE_ORDER,
        confidence=0.88,
        rationale="Titled PURCHASE ORDER.",
    )


async def test_sends_first_pages_with_low_detail_images() -> None:
    llm = FakeLLMClient({LLMClassification: _answer()})

    await _classifier(llm, max_pages=2).classify(CONTENT)

    [call] = llm.calls
    assert call.instructions == CLASSIFICATION_INSTRUCTIONS
    assert call.response_model is LLMClassification
    assert "PURCHASE ORDER PO-77" in call.text
    assert "Terms and conditions" not in call.text
    assert [(image.data, image.detail) for image in call.images] == [(b"page-2-png", "low")]


@pytest.mark.parametrize(("rationale", "expected"), [("   ", None), ("x" * 5000, "x" * 1000)])
async def test_rationale_is_normalised_to_schema_limits(
    rationale: str, expected: str | None
) -> None:
    llm = FakeLLMClient({LLMClassification: _answer(rationale)})

    result = await _classifier(llm).classify(CONTENT)

    assert result.rationale == expected


async def test_llm_errors_propagate() -> None:
    llm = FakeLLMClient({LLMClassification: LLMUnavailableError("down")})

    with pytest.raises(LLMUnavailableError):
        await _classifier(llm).classify(CONTENT)


def test_instructions_guard_against_prompt_injection_and_guessing() -> None:
    assert "untrusted" in CLASSIFICATION_INSTRUCTIONS
    assert "unknown" in CLASSIFICATION_INSTRUCTIONS
    for document_type in DocumentType:
        assert f"- {document_type.value}:" in CLASSIFICATION_INSTRUCTIONS
