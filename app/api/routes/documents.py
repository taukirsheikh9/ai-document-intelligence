"""Document upload, status, listing and deletion endpoints."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, File, Query, Request, Response, UploadFile, status

from app.api.dependencies import DocumentProcessorDep, DocumentStoreDep, SettingsDep
from app.api.examples import COMPLETED_INVOICE_EXAMPLE, PENDING_EXAMPLE
from app.core.errors import DocumentInProgressError, DocumentNotFoundError
from app.schemas.enums import DocumentType, ProcessingStatus
from app.schemas.errors import ErrorResponse
from app.schemas.listing import DocumentList, DocumentSummary
from app.schemas.processing import DocumentProcessingResult
from app.services.document_store import DocumentFilter
from app.validation.file_validation import validate_upload

router = APIRouter(prefix="/documents", tags=["documents"])

_READ_CHUNK_SIZE = 1024 * 1024
_IN_PROGRESS = frozenset({ProcessingStatus.PENDING, ProcessingStatus.PROCESSING})
_NOT_FOUND_RESPONSE = {"model": ErrorResponse, "description": "Unknown document ID."}


def _json_example(example: dict[str, object]) -> dict[str, object]:
    return {"application/json": {"example": example}}


async def _read_upload(file: UploadFile, max_bytes: int) -> bytes:
    """Read the upload, stopping as soon as it is known to exceed ``max_bytes``."""
    buffer = bytearray()
    while len(buffer) <= max_bytes and (chunk := await file.read(_READ_CHUNK_SIZE)):
        buffer.extend(chunk)
    return bytes(buffer)


@router.post(
    "",
    response_model=DocumentProcessingResult,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a document for processing",
    responses={
        200: {
            "model": DocumentProcessingResult,
            "description": "Processed synchronously (``wait=true``).",
            "content": _json_example(COMPLETED_INVOICE_EXAMPLE),
        },
        202: {
            "description": "Accepted for background processing.",
            "content": _json_example(PENDING_EXAMPLE),
        },
        400: {"model": ErrorResponse, "description": "Empty file."},
        413: {"model": ErrorResponse, "description": "File too large."},
        415: {"model": ErrorResponse, "description": "Unsupported file type."},
        422: {"model": ErrorResponse, "description": "Malformed file or invalid request."},
    },
)
async def upload_document(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    settings: SettingsDep,
    processor: DocumentProcessorDep,
    file: Annotated[UploadFile, File(description="PDF, PNG or JPEG document.")],
    wait: Annotated[
        bool,
        Query(description="Process synchronously and return the final result (200)."),
    ] = False,
) -> DocumentProcessingResult:
    """Validate and register a document.

    By default processing runs in the background and the response is ``202 Accepted`` with a
    ``Location`` header pointing at the status endpoint. With ``wait=true`` the final result is
    returned directly. Processing failures (e.g. the LLM is unavailable) are reported in the
    result with status ``failed``, not as an HTTP error.
    """
    data = await _read_upload(file, settings.max_upload_size_bytes)
    document = validate_upload(
        filename=file.filename,
        declared_content_type=file.content_type,
        data=data,
        max_size_bytes=settings.max_upload_size_bytes,
    )
    record = await processor.register(document)

    if wait:
        response.status_code = status.HTTP_200_OK
        return await processor.process(record, document)

    background_tasks.add_task(processor.process, record, document)
    response.headers["Location"] = str(
        request.url_for("get_document", document_id=record.document_id)
    )
    return record


@router.get(
    "",
    response_model=DocumentList,
    summary="List documents",
)
async def list_documents(
    store: DocumentStoreDep,
    status_filter: Annotated[
        ProcessingStatus | None, Query(alias="status", description="Filter by status.")
    ] = None,
    document_type: Annotated[
        DocumentType | None, Query(description="Filter by classified document type.")
    ] = None,
    needs_review: Annotated[
        bool | None, Query(description="Filter by the review flag.")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentList:
    """List processed and in-progress documents, newest first."""
    criteria = DocumentFilter(
        status=status_filter, document_type=document_type, needs_review=needs_review
    )
    results, total = await store.query(criteria, limit=limit, offset=offset)
    return DocumentList(
        items=[DocumentSummary.from_result(result) for result in results],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{document_id}",
    name="get_document",
    response_model=DocumentProcessingResult,
    summary="Get document processing status and result",
    responses={
        200: {"content": _json_example(COMPLETED_INVOICE_EXAMPLE)},
        404: _NOT_FOUND_RESPONSE,
    },
)
async def get_document(document_id: UUID, store: DocumentStoreDep) -> DocumentProcessingResult:
    result = await store.get(document_id)
    if result is None:
        raise DocumentNotFoundError(f"Document {document_id} was not found.")
    return result


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Delete a document result",
    responses={
        404: _NOT_FOUND_RESPONSE,
        409: {"model": ErrorResponse, "description": "The document is still being processed."},
    },
)
async def delete_document(document_id: UUID, store: DocumentStoreDep) -> Response:
    """Delete a completed or failed result and its extracted data. Uploaded files are never
    persisted, so nothing else remains on the server."""
    result = await store.get(document_id)
    if result is None:
        raise DocumentNotFoundError(f"Document {document_id} was not found.")
    if result.status in _IN_PROGRESS:
        raise DocumentInProgressError(
            f"Document {document_id} is still being processed; delete it once it has "
            "completed or failed."
        )
    await store.delete(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
