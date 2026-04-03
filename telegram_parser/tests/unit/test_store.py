"""Unit tests for the MessageStore (mocked DB)."""
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.ingestion.preprocessor import MessageChunk, ProcessedMessage, compute_hash


def make_processed(mid: int, text: str, group_id: int = 1) -> ProcessedMessage:
    return ProcessedMessage(
        group_id=group_id, group_name="test", message_id=mid,
        date=datetime(2024, 1, 1, tzinfo=timezone.utc),
        author_id=None, author_username=None, author_name=None,
        text=text, reply_to_msg_id=None, views=None, forwards=None,
        content_hash=compute_hash(text), chunk_type="single",
    )


def make_chunk(first_mid: int, text: str, group_id: int = 1) -> MessageChunk:
    mids = [first_mid + i for i in range(5)]
    return MessageChunk(
        group_id=group_id, group_name="test",
        first_message_id=mids[0], last_message_id=mids[-1],
        message_ids=mids,
        message_count=5, date_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        date_to=datetime(2024, 1, 1, 1, 0, tzinfo=timezone.utc),
        text=text, content_hash=compute_hash(text), token_count=len(text.split()),
    )


def make_mock_engine():
    mock_conn = AsyncMock()
    mock_cm = AsyncMock()
    mock_cm.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_cm.__aexit__ = AsyncMock(return_value=False)
    mock_engine = MagicMock()
    mock_engine.connect = MagicMock(return_value=mock_cm)
    mock_engine.begin = MagicMock(return_value=mock_cm)
    return mock_engine, mock_conn


# ── Raw message tests ──

@pytest.mark.asyncio
async def test_get_cursor_returns_zero_for_new():
    from src.ingestion.store import MessageStore
    engine, conn = make_mock_engine()
    mock_result = MagicMock()
    mock_result.fetchone.return_value = None
    conn.execute = AsyncMock(return_value=mock_result)
    store = MessageStore(engine)
    assert await store.get_cursor(999) == 0


@pytest.mark.asyncio
async def test_upsert_messages_empty():
    from src.ingestion.store import MessageStore
    engine, _ = make_mock_engine()
    store = MessageStore(engine)
    assert await store.upsert_messages([]) == 0


@pytest.mark.asyncio
async def test_upsert_messages_counts():
    from src.ingestion.store import MessageStore
    engine, conn = make_mock_engine()
    mock_result = MagicMock()
    mock_result.fetchone.return_value = (1,)
    conn.execute = AsyncMock(return_value=mock_result)
    store = MessageStore(engine)
    assert await store.upsert_messages([make_processed(1, "hi"), make_processed(2, "bye")]) == 2


@pytest.mark.asyncio
async def test_filter_new_hashes_empty():
    from src.ingestion.store import MessageStore
    engine, _ = make_mock_engine()
    store = MessageStore(engine)
    assert await store.filter_new_hashes(1, []) == set()


@pytest.mark.asyncio
async def test_filter_new_hashes_returns_new():
    from src.ingestion.store import MessageStore
    engine, conn = make_mock_engine()
    mock_result = MagicMock()
    mock_result.fetchall.return_value = [("existing",)]
    conn.execute = AsyncMock(return_value=mock_result)
    store = MessageStore(engine)
    result = await store.filter_new_hashes(1, ["existing", "new"])
    assert result == {"new"}


@pytest.mark.asyncio
async def test_get_parent_texts_empty():
    from src.ingestion.store import MessageStore
    engine, _ = make_mock_engine()
    store = MessageStore(engine)
    assert await store.get_parent_texts(1, []) == {}


# ── Chunk tests ──

@pytest.mark.asyncio
async def test_upsert_chunks_empty():
    from src.ingestion.store import MessageStore
    engine, _ = make_mock_engine()
    store = MessageStore(engine)
    assert await store.upsert_chunks([]) == 0


@pytest.mark.asyncio
async def test_upsert_chunks_inserts():
    from src.ingestion.store import MessageStore
    engine, conn = make_mock_engine()
    mock_result = MagicMock()
    mock_result.fetchone.return_value = (1,)
    conn.execute = AsyncMock(return_value=mock_result)
    store = MessageStore(engine)
    assert await store.upsert_chunks([make_chunk(1, "chunk text")]) == 1


@pytest.mark.asyncio
async def test_filter_new_chunk_hashes_empty():
    from src.ingestion.store import MessageStore
    engine, _ = make_mock_engine()
    store = MessageStore(engine)
    assert await store.filter_new_chunk_hashes(1, []) == set()


@pytest.mark.asyncio
async def test_upsert_chunk_embeddings_empty():
    from src.ingestion.store import MessageStore
    engine, _ = make_mock_engine()
    store = MessageStore(engine)
    assert await store.upsert_chunk_embeddings([]) == 0


@pytest.mark.asyncio
async def test_upsert_chunk_embeddings_updates():
    from src.ingestion.store import MessageStore
    engine, conn = make_mock_engine()
    mock_result = MagicMock()
    mock_result.rowcount = 1
    conn.execute = AsyncMock(return_value=mock_result)
    store = MessageStore(engine)
    rows = [{"chunk_id": 1, "embedding": [0.1] * 1024, "embedding_model": "test"}]
    assert await store.upsert_chunk_embeddings(rows) == 1


@pytest.mark.asyncio
async def test_get_chunks_without_embeddings():
    from src.ingestion.store import MessageStore
    engine, conn = make_mock_engine()
    mock_result = MagicMock()
    mock_result.fetchall.return_value = [(1, "text")]
    conn.execute = AsyncMock(return_value=mock_result)
    store = MessageStore(engine)
    result = await store.get_chunks_without_embeddings(limit=10)
    assert len(result) == 1
    assert result[0]["chunk_id"] == 1


@pytest.mark.asyncio
async def test_get_chunk_embedding_stats():
    from src.ingestion.store import MessageStore
    engine, conn = make_mock_engine()
    mock_result = MagicMock()
    mock_result.fetchone.return_value = (100, 80)
    conn.execute = AsyncMock(return_value=mock_result)
    store = MessageStore(engine)
    stats = await store.get_chunk_embedding_stats()
    assert stats["total"] == 100
    assert stats["embedded"] == 80
    assert stats["coverage_pct"] == 80.0


@pytest.mark.asyncio
async def test_get_stats():
    from src.ingestion.store import MessageStore
    engine, conn = make_mock_engine()
    results = [MagicMock(), MagicMock(), MagicMock()]
    results[0].scalar.return_value = 1000
    results[1].scalar.return_value = 3
    results[2].scalar.return_value = None
    conn.execute = AsyncMock(side_effect=results)
    store = MessageStore(engine)
    stats = await store.get_stats()
    assert stats["total_messages"] == 1000
