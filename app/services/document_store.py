"""Storage for document processing results."""

from collections import OrderedDict
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from app.schemas.enums import DocumentType, ProcessingStatus
from app.schemas.processing import DocumentProcessingResult


@dataclass(frozen=True, slots=True)
class DocumentFilter:
    """Criteria for listing documents; ``None`` means "any"."""

    status: ProcessingStatus | None = None
    document_type: DocumentType | None = None
    needs_review: bool | None = None

    def matches(self, result: DocumentProcessingResult) -> bool:
        document_type = result.classification.document_type if result.classification else None
        return (
            (self.status is None or result.status is self.status)
            and (self.document_type is None or document_type is self.document_type)
            and (self.needs_review is None or result.needs_review is self.needs_review)
        )


class DocumentStore(Protocol):
    async def save(self, result: DocumentProcessingResult) -> None: ...

    async def get(self, document_id: UUID) -> DocumentProcessingResult | None: ...

    async def query(
        self, criteria: DocumentFilter, *, limit: int, offset: int
    ) -> tuple[list[DocumentProcessingResult], int]:
        """Return one page of matching results, newest first, and the total match count."""
        ...

    async def delete(self, document_id: UUID) -> bool:
        """Delete a result; return ``False`` if it did not exist."""
        ...


class InMemoryDocumentStore:
    """Bounded, process-local store. Oldest entries are evicted once ``max_items`` is reached.

    Suitable for a single-process deployment; replace with Redis or a database to share state
    across workers. Methods never await internally, so they are atomic on the event loop.
    """

    def __init__(self, max_items: int) -> None:
        if max_items <= 0:
            raise ValueError("max_items must be positive")
        self._max_items = max_items
        self._items: OrderedDict[UUID, DocumentProcessingResult] = OrderedDict()

    async def save(self, result: DocumentProcessingResult) -> None:
        self._items[result.document_id] = result
        self._items.move_to_end(result.document_id)
        while len(self._items) > self._max_items:
            self._items.popitem(last=False)

    async def get(self, document_id: UUID) -> DocumentProcessingResult | None:
        return self._items.get(document_id)

    async def query(
        self, criteria: DocumentFilter, *, limit: int, offset: int
    ) -> tuple[list[DocumentProcessingResult], int]:
        matches = sorted(
            (result for result in self._items.values() if criteria.matches(result)),
            key=lambda result: result.created_at,
            reverse=True,
        )
        return matches[offset : offset + limit], len(matches)

    async def delete(self, document_id: UUID) -> bool:
        return self._items.pop(document_id, None) is not None

    def __len__(self) -> int:
        return len(self._items)
