"""Application exceptions and handlers that render a consistent error envelope."""

import logging
from enum import StrEnum
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.schemas.errors import ErrorDetail, ErrorResponse

logger = logging.getLogger(__name__)


class ErrorCode(StrEnum):
    VALIDATION_ERROR = "validation_error"
    NOT_FOUND = "not_found"
    METHOD_NOT_ALLOWED = "method_not_allowed"
    HTTP_ERROR = "http_error"
    INTERNAL_ERROR = "internal_error"
    EMPTY_FILE = "empty_file"
    FILE_TOO_LARGE = "file_too_large"
    UNSUPPORTED_FILE_TYPE = "unsupported_file_type"
    MALFORMED_FILE = "malformed_file"
    ENCRYPTED_DOCUMENT = "encrypted_document"
    TOO_MANY_PAGES = "too_many_pages"
    DOCUMENT_NOT_FOUND = "document_not_found"
    DOCUMENT_IN_PROGRESS = "document_in_progress"
    UNAUTHORIZED = "unauthorized"
    PROCESSING_FAILED = "processing_failed"
    LLM_NOT_CONFIGURED = "llm_not_configured"
    LLM_UNAVAILABLE = "llm_unavailable"
    LLM_INVALID_RESPONSE = "llm_invalid_response"


class AppError(Exception):
    """Base class for expected, client-presentable application errors.

    Subclasses set ``status_code`` and ``code``; the message must be safe to return to clients.
    """

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    code: str = ErrorCode.INTERNAL_ERROR

    def __init__(
        self,
        message: str,
        *,
        details: Any = None,
        status_code: int | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code


class EmptyFileError(AppError):
    status_code = status.HTTP_400_BAD_REQUEST
    code = ErrorCode.EMPTY_FILE


class FileTooLargeError(AppError):
    status_code = 413
    code = ErrorCode.FILE_TOO_LARGE


class UnsupportedFileTypeError(AppError):
    status_code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    code = ErrorCode.UNSUPPORTED_FILE_TYPE


class MalformedFileError(AppError):
    status_code = 422
    code = ErrorCode.MALFORMED_FILE


class DocumentNotFoundError(AppError):
    status_code = status.HTTP_404_NOT_FOUND
    code = ErrorCode.DOCUMENT_NOT_FOUND


class DocumentInProgressError(AppError):
    status_code = status.HTTP_409_CONFLICT
    code = ErrorCode.DOCUMENT_IN_PROGRESS


class AuthenticationError(AppError):
    status_code = status.HTTP_401_UNAUTHORIZED
    code = ErrorCode.UNAUTHORIZED


class EncryptedDocumentError(AppError):
    status_code = 422
    code = ErrorCode.ENCRYPTED_DOCUMENT


class TooManyPagesError(AppError):
    status_code = 422
    code = ErrorCode.TOO_MANY_PAGES


class LLMNotConfiguredError(AppError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = ErrorCode.LLM_NOT_CONFIGURED


class LLMUnavailableError(AppError):
    """The LLM provider could not be reached or rejected the request."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = ErrorCode.LLM_UNAVAILABLE


class LLMResponseError(AppError):
    """The LLM answered, but not with a usable structured response."""

    status_code = status.HTTP_502_BAD_GATEWAY
    code = ErrorCode.LLM_INVALID_RESPONSE


class ConfigurationError(Exception):
    """Invalid or unusable server configuration detected at startup (not client-facing)."""


_HTTP_STATUS_CODES: dict[int, ErrorCode] = {
    status.HTTP_404_NOT_FOUND: ErrorCode.NOT_FOUND,
    status.HTTP_405_METHOD_NOT_ALLOWED: ErrorCode.METHOD_NOT_ALLOWED,
}


def _error_response(
    request: Request,
    *,
    status_code: int,
    code: str,
    message: str,
    details: Any = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            details=details,
            request_id=getattr(request.state, "request_id", None),
        )
    )
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(mode="json", exclude_none=True),
        headers=headers,
    )


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        log_level = logging.ERROR if exc.status_code >= 500 else logging.WARNING
        logger.log(log_level, "Application error [%s]: %s", exc.code, exc.message)
        return _error_response(
            request,
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            details=exc.details,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Only expose location, message and type: raw inputs may be large or sensitive.
        details = [
            {"loc": list(err.get("loc", ())), "message": err.get("msg"), "type": err.get("type")}
            for err in exc.errors()
        ]
        return _error_response(
            request,
            status_code=422,
            code=ErrorCode.VALIDATION_ERROR,
            message="Request validation failed.",
            details=details,
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        message = exc.detail if isinstance(exc.detail, str) else "HTTP error."
        return _error_response(
            request,
            status_code=exc.status_code,
            code=_HTTP_STATUS_CODES.get(exc.status_code, ErrorCode.HTTP_ERROR),
            message=message,
            headers=exc.headers,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error while processing %s %s", request.method, request.url.path)
        return _error_response(
            request,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code=ErrorCode.INTERNAL_ERROR,
            message="An unexpected error occurred.",
        )
