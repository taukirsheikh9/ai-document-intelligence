from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from app.schemas.classification import ClassificationResult
from app.schemas.enums import DocumentType, ProcessingStatus
from app.schemas.processing import DocumentMetadata, DocumentProcessingResult
from app.services.document_store import DocumentFilter, InMemoryDocumentStore

pytestmark = pytest.mark.anyio

_EPOCH = datetime(2024, 1, 1, tzinfo=UTC)


def _record(
    minute: int = 0,
    *,
    status: ProcessingStatus = ProcessingStatus.PENDING,
    document_type: DocumentType | None = None,
    needs_review: bool | None = None,
) -> DocumentProcessingResult:
    return DocumentProcessingResult(
        document_id=uuid4(),
        status=status,
        metadata=DocumentMetadata(filename="a.pdf", content_type="application/pdf", size_bytes=1),
        classification=(
            ClassificationResult(document_type=document_type, confidence=0.9)
            if document_type
            else None
        ),
        needs_review=needs_review,
        created_at=_EPOCH + timedelta(minutes=minute),
    )


async def test_save_and_get() -> None:
    store = InMemoryDocumentStore(max_items=10)
    record = _record()

    await store.save(record)

    assert await store.get(record.document_id) == record
    assert await store.get(uuid4()) is None


async def test_save_overwrites_existing_record() -> None:
    store = InMemoryDocumentStore(max_items=10)
    record = _record()
    await store.save(record)

    updated = record.model_copy(update={"status": ProcessingStatus.PROCESSING})
    await store.save(updated)

    stored = await store.get(record.document_id)
    assert stored is not None
    assert stored.status is ProcessingStatus.PROCESSING
    assert len(store) == 1


async def test_evicts_least_recently_saved_records() -> None:
    store = InMemoryDocumentStore(max_items=2)
    first, second, third = _record(), _record(), _record()

    await store.save(first)
    await store.save(second)
    await store.save(first)  # refreshes ``first``
    await store.save(third)

    assert await store.get(second.document_id) is None
    assert await store.get(first.document_id) is not None
    assert await store.get(third.document_id) is not None
    assert len(store) == 2


def test_rejects_non_positive_capacity() -> None:
    with pytest.raises(ValueError):
        InMemoryDocumentStore(max_items=0)


async def test_query_returns_newest_first_with_total() -> None:
    store = InMemoryDocumentStore(max_items=10)
    old, new, middle = _record(0), _record(2), _record(1)
    for record in (old, new, middle):
        await store.save(record)
    await store.save(old)  # updating a record does not change its position

    results, total = await store.query(DocumentFilter(), limit=10, offset=0)

    assert [r.document_id for r in results] == [
        new.document_id,
        middle.document_id,
        old.document_id,
    ]
    assert total == 3


@pytest.mark.parametrize(
    ("limit", "offset", "expected"),
    [(2, 0, [4, 3]), (2, 2, [2, 1]), (2, 4, [0]), (2, 5, []), (10, 1, [3, 2, 1, 0])],
)
async def test_query_paginates(limit: int, offset: int, expected: list[int]) -> None:
    store = InMemoryDocumentStore(max_items=10)
    records = [_record(minute) for minute in range(5)]
    for record in records:
        await store.save(record)

    results, total = await store.query(DocumentFilter(), limit=limit, offset=offset)

    assert results == [records[index] for index in expected]
    assert total == 5


async def test_query_filters_combine() -> None:
    store = InMemoryDocumentStore(max_items=10)
    target = _record(
        status=ProcessingStatus.COMPLETED, document_type=DocumentType.INVOICE, needs_review=True
    )
    others = [
        _record(status=ProcessingStatus.COMPLETED, document_type=DocumentType.INVOICE),
        _record(
            status=ProcessingStatus.COMPLETED,
            document_type=DocumentType.RECEIPT,
            needs_review=True,
        ),
        _record(status=ProcessingStatus.PROCESSING, document_type=DocumentType.INVOICE),
        _record(),
    ]
    for record in (target, *others):
        await store.save(record)
    criteria = DocumentFilter(
        status=ProcessingStatus.COMPLETED, document_type=DocumentType.INVOICE, needs_review=True
    )

    results, total = await store.query(criteria, limit=10, offset=0)

    assert results == [target]
    assert total == 1


@pytest.mark.parametrize(
    ("criteria", "expected"),
    [
        (DocumentFilter(), 3),
        (DocumentFilter(status=ProcessingStatus.PENDING), 1),
        (DocumentFilter(document_type=DocumentType.CONTRACT), 1),
        (DocumentFilter(needs_review=False), 1),
        (DocumentFilter(needs_review=True), 0),
    ],
)
async def test_query_single_filters(criteria: DocumentFilter, expected: int) -> None:
    store = InMemoryDocumentStore(max_items=10)
    await store.save(_record())
    await store.save(
        _record(status=ProcessingStatus.COMPLETED, document_type=DocumentType.CONTRACT)
    )
    await store.save(_record(status=ProcessingStatus.COMPLETED, needs_review=False))

    _, total = await store.query(criteria, limit=10, offset=0)

    assert total == expected


async def test_delete() -> None:
    store = InMemoryDocumentStore(max_items=10)
    record = _record()
    await store.save(record)

    assert await store.delete(record.document_id) is True
    assert await store.get(record.document_id) is None
    assert await store.delete(record.document_id) is False
    assert len(store) == 0
