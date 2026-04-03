"""E2E tests against real PostgreSQL. Run: DATABASE_URL=... uv run pytest tests/e2e -v"""
import hashlib
import os
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql+asyncpg://tgparser:changeme@localhost:5433/tgparser")


def sha256(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()


@pytest_asyncio.fixture
async def engine() -> AsyncEngine:
    eng = create_async_engine(DATABASE_URL, pool_pre_ping=True, pool_size=2)
    async with eng.connect() as conn:
        await conn.execute(text("SELECT 1"))

    async with eng.begin() as conn:
        await conn.execute(text("DELETE FROM message_chunks WHERE group_id BETWEEN 99901 AND 99905"))
        await conn.execute(text("DELETE FROM telegram_messages WHERE group_id BETWEEN 99901 AND 99905"))
        await conn.execute(text("DELETE FROM ingestion_cursors WHERE group_id BETWEEN 99901 AND 99905"))

    yield eng
    await eng.dispose()


@pytest.mark.asyncio
async def test_ingestion_store_pipeline(engine):
    from src.ingestion.store import MessageStore
    from src.ingestion.preprocessor import ProcessedMessage

    store = MessageStore(engine)
    now = datetime.now(timezone.utc)
    messages = [
        ProcessedMessage(
            group_id=99901, group_name="e2e_test_group", message_id=i,
            date=now - timedelta(hours=10 - i), author_id=1000,
            author_username="testuser", author_name="Test", text=f"E2E msg {i}",
            reply_to_msg_id=None, views=10, forwards=0,
            content_hash=sha256(f"E2E msg {i}"), chunk_type="single",
        )
        for i in range(1, 11)
    ]
    inserted = await store.upsert_messages(messages)
    assert inserted == 10
    assert await store.upsert_messages(messages) == 0

    await store.update_cursor(99901, "e2e_test_group", 10, 10)
    assert await store.get_cursor(99901) == 10


@pytest.mark.asyncio
async def test_embedding_storage_and_vector_search(engine):
    from src.ingestion.store import MessageStore
    from src.ingestion.preprocessor import ProcessedMessage
    from src.retrieval.searcher import Searcher
    from src.models import SearchRequest

    store = MessageStore(engine)
    now = datetime.now(timezone.utc)
    dim = 1024
    data = [(1, "Citizenship documents"), (2, "Apartment rental"), (3, "AI news")]
    msgs = [
        ProcessedMessage(
            group_id=99902, group_name="e2e_emb", message_id=mid,
            date=now - timedelta(hours=i), author_id=None, author_username=None,
            author_name=None, text=t, reply_to_msg_id=None, views=None,
            forwards=None, content_hash=sha256(t), chunk_type="single",
        )
        for i, (mid, t) in enumerate(data)
    ]
    await store.upsert_messages(msgs)

    from src.ingestion.preprocessor import chunk_messages

    chunks = chunk_messages(msgs, max_tokens=10_000)
    assert len(chunks) == 1
    assert await store.upsert_chunks(chunks) == 1
    async with engine.connect() as conn:
        r = await conn.execute(
            text("SELECT id FROM message_chunks WHERE group_id = 99902 ORDER BY id DESC LIMIT 1"),
        )
        chunk_row_id = r.scalar()
    assert chunk_row_id is not None
    chunk_vec = [0.9] + [0.1] * (dim - 1)
    assert await store.upsert_chunk_embeddings(
        [{"chunk_id": chunk_row_id, "embedding": chunk_vec, "embedding_model": "e2e-test"}]
    ) == 1
    await store.update_cursor(99902, "e2e_emb", 3, 3)

    # Search — query vector closest to chunk embedding (aligned with message 1 theme)
    mock_embedder = AsyncMock()
    mock_embedder.embed_query = AsyncMock(return_value=[0.85] + [0.15] * (dim - 1))

    searcher = Searcher(engine, mock_embedder, top_k_retrieval=10)
    response = await searcher.search(SearchRequest(query="citizenship", top_k=1, group_ids=[99902]))
    assert response.total_returned == 1
    assert response.results[0].chunk_id == chunk_row_id
    assert response.results[0].first_message_id == 1
    assert response.results[0].score > 0.9


@pytest.mark.asyncio
async def test_context_window(engine):
    from src.ingestion.store import MessageStore
    from src.ingestion.preprocessor import ProcessedMessage

    store = MessageStore(engine)
    now = datetime.now(timezone.utc)
    msgs = [
        ProcessedMessage(
            group_id=99903, group_name="e2e_ctx", message_id=i,
            date=now - timedelta(hours=24 - i), author_id=None,
            author_username=f"u{i}", author_name=f"U{i}",
            text=f"Msg hour {i}", reply_to_msg_id=None, views=None,
            forwards=None, content_hash=sha256(f"Msg hour {i}"), chunk_type="single",
        )
        for i in range(1, 25)
    ]
    await store.upsert_messages(msgs)

    target = now - timedelta(hours=12)
    delta = timedelta(hours=3)
    async with engine.connect() as conn:
        result = await conn.execute(text("""
            SELECT message_id FROM telegram_messages
            WHERE group_id = 99903 AND date BETWEEN :f AND :t AND message_id != 12
            ORDER BY date LIMIT 50
        """), {"f": target - delta, "t": target + delta})
        ctx = result.fetchall()
    assert len(ctx) >= 4


@pytest.mark.asyncio
async def test_preprocessor_thread_chain():
    from src.ingestion.parser import RawMessage
    from src.ingestion.preprocessor import preprocess

    now = datetime.now(timezone.utc)
    msgs = [
        RawMessage(group_id=99904, group_name="e2e_pp", message_id=100, date=now, author_id=1, author_username="a", author_name="A", text="<b>Question</b>", reply_to_msg_id=None, views=5, forwards=0),
        RawMessage(group_id=99904, group_name="e2e_pp", message_id=101, date=now, author_id=2, author_username="b", author_name="B", text="Answer", reply_to_msg_id=100, views=3, forwards=0),
        RawMessage(group_id=99904, group_name="e2e_pp", message_id=102, date=now, author_id=1, author_username="a", author_name="A", text="", reply_to_msg_id=None, views=0, forwards=0),
    ]
    processed = preprocess(msgs)
    assert len(processed) == 2
    reply = [p for p in processed if p.message_id == 101][0]
    assert reply.chunk_type == "thread_chain"
    assert "[Context]:" in reply.text


@pytest.mark.asyncio
async def test_embedding_stats(engine):
    from src.ingestion.store import MessageStore

    store = MessageStore(engine)
    stats = await store.get_embedding_stats()
    assert "total" in stats
    assert "embedded" in stats
    assert "coverage_pct" in stats


@pytest.mark.asyncio
async def test_schema_integrity(engine):
    async with engine.connect() as conn:
        r = await conn.execute(text("SELECT extname FROM pg_extension WHERE extname = 'vector'"))
        assert r.fetchone() is not None

        r = await conn.execute(text("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"))
        tables = [row[0] for row in r.fetchall()]
        for t in ("telegram_messages", "ingestion_cursors"):
            assert t in tables

        r = await conn.execute(text("SELECT indexname FROM pg_indexes WHERE indexname = 'idx_tg_messages_embedding'"))
        assert r.fetchone() is not None
