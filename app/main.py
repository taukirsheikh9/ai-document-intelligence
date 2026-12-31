"""FastAPI application factory and ASGI entrypoint (``uvicorn app.main:app``)."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.router import api_router
from app.classification.classifier import LLMDocumentClassifier
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import request_id_middleware
from app.extraction.data_extractor import LLMDataExtractor
from app.extraction.ocr import create_ocr_engine
from app.extraction.text_extraction import PyMuPDFTextExtractor
from app.llm.client import LLMClient, UnconfiguredLLMClient
from app.llm.openai_client import create_llm_client
from app.services.document_processor import DocumentProcessor
from app.services.document_store import InMemoryDocumentStore
from app.validation.document_validation import DocumentValidator

logger = logging.getLogger(__name__)

OPENAPI_TAGS = [
    {
        "name": "documents",
        "description": "Upload documents and retrieve the classified, extracted and validated "
        "result. Every extracted field carries a status (extracted, uncertain or missing), "
        "a confidence score and the source text it was read from.",
    },
    {"name": "document types", "description": "Supported document types."},
    {"name": "health", "description": "Service status. Never requires an API key."},
]


def create_app(settings: Settings | None = None, *, llm_client: LLMClient | None = None) -> FastAPI:
    """Build the application. ``llm_client`` overrides the client built from settings
    (e.g. a fake in tests); the caller then owns its lifecycle."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    owned_llm_client = None if llm_client is not None else create_llm_client(settings)
    llm: LLMClient = llm_client or owned_llm_client or UnconfiguredLLMClient()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Starting %s v%s (environment=%s, llm_configured=%s)",
            settings.app_name,
            settings.app_version,
            settings.environment,
            not isinstance(llm, UnconfiguredLLMClient),
        )
        if isinstance(llm, UnconfiguredLLMClient):
            logger.warning("OPENAI_API_KEY is not set; document processing will fail.")
        if settings.api_key is None and settings.is_production:
            logger.warning("API_KEY is not set; document endpoints are publicly accessible.")
        yield
        if owned_llm_client is not None:
            await owned_llm_client.aclose()
        logger.info("Shutting down %s", settings.app_name)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Extract structured, validated data from business documents using LLMs.",
        openapi_tags=OPENAPI_TAGS,
        lifespan=lifespan,
        docs_url=None if settings.is_production else "/docs",
        redoc_url=None,
    )
    app.state.settings = settings
    app.state.document_store = InMemoryDocumentStore(settings.document_store_max_items)
    text_extractor = PyMuPDFTextExtractor(
        max_pages=settings.max_pages,
        min_chars_per_page=settings.min_text_chars_per_page,
        ocr_engine=create_ocr_engine(settings),
        ocr_dpi=settings.ocr_dpi,
        page_image_dpi=settings.page_image_dpi,
        page_image_max_px=settings.page_image_max_px,
    )
    classifier = LLMDocumentClassifier(
        llm,
        max_pages=settings.classification_max_pages,
        max_chars=settings.classification_max_chars,
    )
    data_extractor = LLMDataExtractor(llm, max_chars=settings.extraction_max_chars)
    app.state.document_processor = DocumentProcessor(
        app.state.document_store,
        text_extractor,
        classifier,
        data_extractor,
        validator=DocumentValidator(
            min_classification_confidence=settings.classification_min_confidence,
            min_field_confidence=settings.extraction_min_confidence,
        ),
    )

    app.middleware("http")(request_id_middleware)
    register_exception_handlers(app)
    app.include_router(api_router, prefix=settings.api_prefix)

    return app


app = create_app()
