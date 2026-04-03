"""Integration tests for the vector retrieval searcher."""
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text

from src.ingestion.preprocessor import compute_hash
from src.models import SearchRequest


async def seed_message_with_embedding(engine, *, group_id, group_name, message_id, text_content, embedding):
    async with engine.begin() as conn:
        await conn.execute(text("""
            INSERT INTO telegram_messages (group_id, group_name, message_id, date, text, content_hash, chunk_type)
            VALUES (:gid, :gname, :mid, :date, :text, :hash, 'single')
            ON CONFLICT (group_id, message_id) DO UPDATE SET text = EXCLUDED.text
        """), {"gid": group_id, "gname": group_name, "mid": message_id,
               "date": datetime(2024, 1, 1, tzinfo=timezone.utc), "text": text_content, "hash": compute_hash(text_content)})

        vector_str = "[" + ",".join(f"{v:.8f}" for v in embedding) + "]"
        await conn.execute(text("""
            UPDATE telegram_messages SET embedding = CAST(:emb AS vector), embedding_model = 'test'
            WHERE group_id = :gid AND message_id = :mid
        """), {"emb": vector_str, "gid": group_id, "mid": message_id})


@pytest.mark.asyncio
async def test_vector_search_returns_nearest(db_engine):
    from src.retrieval.searcher import Searcher

    emb_a = [0.9] + [0.1] * 1023
    await seed_message_with_embedding(db_engine, group_id=9001, group_name="test_vec", message_id=90001, text_content="Msg A", embedding=emb_a)
    emb_b = [0.1] * 1024
    await seed_message_with_embedding(db_engine, group_id=9001, group_name="test_vec", message_id=90002, text_content="Msg B", embedding=emb_b)

    mock_embedder = AsyncMock()
    mock_embedder.embed_query = AsyncMock(return_value=[0.85] + [0.15] * 1023)

    searcher = Searcher(db_engine, mock_embedder, top_k_retrieval=10)
    response = await searcher.search(SearchRequest(query="A", top_k=1))
    assert response.total_returned == 1
    assert response.results[0].message_id == 90001


@pytest.mark.asyncio
async def test_vector_search_filters_by_group(db_engine):
    from src.retrieval.searcher import Searcher

    emb = [0.5] * 1024
    await seed_message_with_embedding(db_engine, group_id=9002, group_name="ga", message_id=90010, text_content="GA", embedding=emb)
    await seed_message_with_embedding(db_engine, group_id=9003, group_name="gb", message_id=90011, text_content="GB", embedding=emb)

    mock_embedder = AsyncMock()
    mock_embedder.embed_query = AsyncMock(return_value=emb)

    searcher = Searcher(db_engine, mock_embedder)
    response = await searcher.search(SearchRequest(query="msg", top_k=10, group_ids=[9002]))
    assert all(r.group_id == 9002 for r in response.results)
