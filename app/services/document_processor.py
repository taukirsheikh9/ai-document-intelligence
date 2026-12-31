"""Document processing lifecycle: pending -> processing -> completed | failed."""

import logging
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from app.classification.classifier import DocumentClassifier
from app.core.errors import AppError, ErrorCode
from app.extraction.data_extractor import DataExtractor
from app.extraction.text_extraction import TextExtractor
from app.models.document import UploadedDocument
from app.schemas.enums import DocumentType, ProcessingStatus
from app.schemas.errors import ErrorDetail
from app.schemas.processing import DocumentMetadata, DocumentProcessingResult
from app.services.document_store import DocumentStore
from app.validation.document_validation import DocumentValidator

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(UTC)


def _apply(record: DocumentProcessingResult, **changes: Any) -> DocumentProcessingResult:
    """Return a re-validated copy of ``record`` (``model_copy`` would skip validation)."""
    return DocumentProcessingResult.model_validate({**record.model_dump(), **changes})


class DocumentProcessor:
    """Orchestrates processing of a single document and records every status transition.

    Pipeline stages (text extraction, classification, field extraction, validation) are
    separate components invoked from :meth:`_run_pipeline`. Progress is saved after each
    stage, so a failed result keeps the output of the stages that succeeded.
    """

    def __init__(
        self,
        store: DocumentStore,
        text_extractor: TextExtractor,
        classifier: DocumentClassifier,
        data_extractor: DataExtractor,
        *,
        validator: DocumentValidator,
    ) -> None:
        self._store = store
        self._text_extractor = text_extractor
        self._classifier = classifier
        self._data_extractor = data_extractor
        self._validator = validator

    async def register(self, document: UploadedDocument) -> DocumentProcessingResult:
        record = DocumentProcessingResult(
            document_id=uuid4(),
            status=ProcessingStatus.PENDING,
            metadata=DocumentMetadata(
                filename=document.filename,
                content_type=document.content_type,
                size_bytes=document.size_bytes,
            ),
            created_at=_now(),
        )
        await self._store.save(record)
        logger.info(
            "Registered document %s (%s, %d bytes)",
            record.document_id,
            document.content_type,
            document.size_bytes,
        )
        return record

    async def process(
        self, record: DocumentProcessingResult, document: UploadedDocument
    ) -> DocumentProcessingResult:
        """Run the pipeline for a registered document. Never raises for pipeline failures:
        they are recorded on the result with status ``failed``."""
        record = await self._save(record, status=ProcessingStatus.PROCESSING)

        try:
            record = await self._run_pipeline(record, document)
        except AppError as exc:
            logger.warning("Processing of %s failed [%s]: %s", record.document_id, exc.code, exc)
            error = ErrorDetail(code=exc.code, message=exc.message, details=exc.details)
            return await self._fail(record, error)
        except Exception:
            logger.exception("Unexpected error while processing %s", record.document_id)
            error = ErrorDetail(
                code=ErrorCode.PROCESSING_FAILED,
                message="Document processing failed unexpectedly.",
            )
            return await self._fail(record, error)

        logger.info("Completed processing of %s", record.document_id)
        return await self._save(record, status=ProcessingStatus.COMPLETED, completed_at=_now())

    async def _run_pipeline(
        self, record: DocumentProcessingResult, document: UploadedDocument
    ) -> DocumentProcessingResult:
        """Run the processing stages and return the record enriched with their output."""
        content = await self._text_extractor.extract(document)
        logger.info(
            "Extracted %d page(s) from %s (method=%s)",
            content.page_count,
            record.document_id,
            content.extraction_method,
        )
        metadata = record.metadata.model_dump() | {
            "page_count": content.page_count,
            "text_extraction_method": content.extraction_method,
        }
        record = await self._save(record, metadata=metadata)

        classification = await self._classifier.classify(content)
        logger.info(
            "Classified %s as %s (confidence=%.2f)",
            record.document_id,
            classification.document_type,
            classification.confidence,
        )
        issues = self._validator.check_classification(classification)
        record = await self._save(
            record,
            classification=classification,
            validation_issues=[*record.validation_issues, *issues],
        )

        extraction = None
        if classification.document_type is DocumentType.UNKNOWN:
            logger.info("Skipping field extraction for unclassified %s", record.document_id)
        else:
            output = await self._data_extractor.extract(content, classification.document_type)
            extraction = output.data
            issues = [*output.issues, *self._validator.check_extraction(extraction)]
            record = await self._save(
                record,
                extraction=extraction,
                validation_issues=[*record.validation_issues, *issues],
            )

        assessment = self._validator.assess(
            classification, extraction, record.validation_issues
        )
        logger.info(
            "Assessed %s: confidence=%s needs_review=%s issues=%d",
            record.document_id,
            assessment.confidence,
            assessment.needs_review,
            len(record.validation_issues),
        )
        return await self._save(
            record, confidence=assessment.confidence, needs_review=assessment.needs_review
        )

    async def _fail(
        self, record: DocumentProcessingResult, error: ErrorDetail
    ) -> DocumentProcessingResult:
        # Start from the latest checkpoint so output of completed stages is preserved.
        latest = await self._store.get(record.document_id) or record
        return await self._save(
            latest, status=ProcessingStatus.FAILED, error=error, completed_at=_now()
        )

    async def _save(
        self, record: DocumentProcessingResult, **changes: Any
    ) -> DocumentProcessingResult:
        updated = _apply(record, **changes)
        await self._store.save(updated)
        return updated
