from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.classification.classifier import LLMClassification
from app.core.config import Settings
from app.extraction.llm_schemas import llm_schema_for
from app.main import create_app
from app.schemas.documents import InvoiceData
from app.schemas.enums import DocumentType
from tests.fakes import FakeLLMClient, found, llm_answer
from tests.sample_documents import INVOICE_TEXT, make_pdf, render_text_image

INVOICE_CLASSIFICATION = LLMClassification(
    rationale="Titled INVOICE and shows an invoice number and total.",
    document_type=DocumentType.INVOICE,
    confidence=0.95,
)

INVOICE_EXTRACTION = llm_answer(
    InvoiceData,
    invoice_number=found("INV-001", evidence="Invoice Number: INV-001"),
    invoice_date=found("2024-03-15", evidence="Invoice Date: 2024-03-15"),
    currency=found("EUR", evidence="1190.00 EUR"),
    total_amount=found("1190.00", evidence="Total: 1190.00 EUR"),
)


@pytest.fixture
def anyio_backend() -> str:
    """Run ``@pytest.mark.anyio`` tests on asyncio only (the app's runtime)."""
    return "asyncio"


@pytest.fixture
def settings() -> Settings:
    # Explicit values take precedence over the process environment and .env,
    # so tests never pick up a developer's real API key.
    return Settings(
        _env_file=None,
        environment="test",
        log_level="WARNING",
        openai_api_key=None,
        api_key=None,
        ocr_enabled=False,
        ocr_provider="none",
    )


@pytest.fixture
def llm_client() -> FakeLLMClient:
    return FakeLLMClient(
        {
            LLMClassification: INVOICE_CLASSIFICATION,
            llm_schema_for(InvoiceData): INVOICE_EXTRACTION,
        }
    )


@pytest.fixture
def app(settings: Settings, llm_client: FakeLLMClient) -> FastAPI:
    return create_app(settings, llm_client=llm_client)


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def pdf_bytes() -> bytes:
    return make_pdf(INVOICE_TEXT)


@pytest.fixture
def png_bytes() -> bytes:
    return render_text_image(INVOICE_TEXT, "png")


@pytest.fixture
def jpeg_bytes() -> bytes:
    return render_text_image(INVOICE_TEXT, "jpeg")
