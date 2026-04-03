"""Integration tests for the ingestion store pipeline."""
from datetime import datetime, timezone

import pytest

from src.ingestion.preprocessor import ProcessedMessage, compute_hash
from src.ingestion.store import MessageStore


def make_processed(message_id: int, text: str, group_id: int = 100, group_name: str = "test_group") -> ProcessedMessage:
    return ProcessedMessage(
        group_id=group_id, group_name=group_name, message_id=message_id,
        date=datetime(2024, 6, 1, tzinfo=timezone.utc),
        author_id=None, author_username=None, author_name=None,
        text=text, reply_to_msg_id=None, views=None, forwards=None,
        content_hash=compute_hash(text), chunk_type="single",
    )


@pytest.mark.asyncio
async def test_upsert_messages_inserts_new(db_engine):
    store = MessageStore(db_engine)
    inserted = await store.upsert_messages([make_processed(1001, "Hello"), make_processed(1002, "Hi there")])
    assert inserted == 2


@pytest.mark.asyncio
async def test_upsert_messages_deduplicates(db_engine):
    store = MessageStore(db_engine)
    msg = make_processed(2001, "Duplicate", group_id=200)
    await store.upsert_messages([msg])
    assert await store.upsert_messages([msg]) == 0


@pytest.mark.asyncio
async def test_cursor(db_engine):
    store = MessageStore(db_engine)
    assert await store.get_cursor(99999) == 0
    await store.update_cursor(300, "g300", 500, 10)
    assert await store.get_cursor(300) == 500
    await store.update_cursor(300, "g300", 200, 0)
    assert await store.get_cursor(300) == 500


@pytest.mark.asyncio
async def test_filter_new_hashes(db_engine):
    store = MessageStore(db_engine)
    msg = make_processed(3001, "existing_msg", group_id=400)
    await store.upsert_messages([msg])
    new = await store.filter_new_hashes(400, [compute_hash("existing_msg"), compute_hash("brand_new")])
    assert compute_hash("brand_new") in new
    assert compute_hash("existing_msg") not in new


@pytest.mark.asyncio
async def test_apply_group_config_flags(db_engine):
    store = MessageStore(db_engine)
    await store.update_cursor(501, "g501", 1, 1)
    await store.update_cursor(502, "g502", 1, 1)
    await store.apply_group_config_flags([501])
    async with db_engine.connect() as conn:
        from sqlalchemy import text
        r = await conn.execute(
            text("SELECT group_id, is_deleted FROM ingestion_cursors WHERE group_id IN (501, 502) ORDER BY group_id"),
        )
        rows = r.fetchall()
    assert rows == [(501, False), (502, True)]
    await store.apply_group_config_flags([501, 502])
    async with db_engine.connect() as conn:
        from sqlalchemy import text
        r = await conn.execute(
            text("SELECT is_deleted FROM ingestion_cursors WHERE group_id = 502"),
        )
        assert r.scalar() is False
    await store.apply_group_config_flags([])
    async with db_engine.connect() as conn:
        from sqlalchemy import text
        r = await conn.execute(text("SELECT bool_and(is_deleted) FROM ingestion_cursors WHERE group_id IN (501, 502)"))
        assert r.scalar() is True
