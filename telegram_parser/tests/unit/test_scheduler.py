"""Unit tests for the ingestion scheduler."""
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.ingestion.parser import RawMessage
from src.ingestion.preprocessor import ProcessedMessage, compute_hash


def make_raw(mid: int, text: str, group_id: int = 1, group_name: str = "g") -> RawMessage:
    return RawMessage(
        group_id=group_id, group_name=group_name, message_id=mid,
        date=datetime(2024, 1, 1, tzinfo=timezone.utc),
        author_id=None, author_username=None, author_name=None,
        text=text, reply_to_msg_id=None, views=None, forwards=None,
    )


def make_processed(mid: int, text: str, group_id: int = 1, group_name: str = "g") -> ProcessedMessage:
    return ProcessedMessage(
        group_id=group_id, group_name=group_name, message_id=mid,
        date=datetime(2024, 1, 1, tzinfo=timezone.utc),
        author_id=None, author_username=None, author_name=None,
        text=text, reply_to_msg_id=None, views=None, forwards=None,
        content_hash=compute_hash(text), chunk_type="single",
    )


def make_settings(**overrides):
    s = MagicMock()
    s.max_messages_per_sync = 1000
    s.chunk_max_tokens = 512
    s.embedding_model = "test-model"
    s.groups_list = ["group1", "group2"]
    for k, v in overrides.items():
        setattr(s, k, v)
    return s


@pytest.fixture
def mock_parser():
    p = AsyncMock()
    p.resolve_group = AsyncMock(return_value=(1, "TestGroup"))
    p.get_newest_message_id = AsyncMock(return_value=10_000)
    p.fetch_history = AsyncMock(side_effect=[
        [make_raw(1, "hello world"), make_raw(2, "another message")],
        [],
    ])
    return p


@pytest.fixture
def mock_store():
    s = AsyncMock()
    s.apply_group_config_flags = AsyncMock()
    s.get_cursor = AsyncMock(return_value=0)
    s.count_messages_for_group = AsyncMock(return_value=42)
    s.get_stats = AsyncMock(
        return_value={"total_messages": 100, "groups_tracked": 2, "last_sync_at": None}
    )
    s.get_chunk_embedding_stats = AsyncMock(
        return_value={"total": 10, "embedded": 8, "coverage_pct": 80.0}
    )
    s.get_parent_texts = AsyncMock(return_value={})
    s.filter_new_hashes = AsyncMock(side_effect=lambda gid, hashes: set(hashes))
    s.upsert_messages = AsyncMock(return_value=2)
    s.update_cursor = AsyncMock()
    s.filter_new_chunk_hashes = AsyncMock(side_effect=lambda gid, hashes: set(hashes))
    s.upsert_chunks = AsyncMock(return_value=1)
    s.upsert_chunk_embeddings = AsyncMock(return_value=1)
    # Mock engine for chunk ID lookup
    s._engine = MagicMock()
    mock_conn = AsyncMock()
    mock_result = MagicMock()
    mock_result.fetchall.return_value = [(1, "somehash")]
    mock_conn.execute = AsyncMock(return_value=mock_result)
    mock_cm = AsyncMock()
    mock_cm.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_cm.__aexit__ = AsyncMock(return_value=False)
    s._engine.connect = MagicMock(return_value=mock_cm)
    return s


@pytest.fixture
def mock_embedder():
    e = AsyncMock()
    e.embed_texts = AsyncMock(return_value=[[0.1] * 1024])
    return e


@pytest.mark.asyncio
async def test_sync_group_happy_path(mock_parser, mock_store, mock_embedder):
    from src.ingestion.scheduler import sync_group
    settings = make_settings()

    with patch("src.ingestion.scheduler.preprocess") as mock_pp:
        mock_pp.return_value = [make_processed(1, "hello"), make_processed(2, "world")]
        await sync_group("group1", mock_parser, mock_store, settings, mock_embedder)

    mock_store.upsert_messages.assert_called_once()
    mock_store.upsert_chunks.assert_called()


@pytest.mark.asyncio
async def test_sync_group_empty_raw_messages(mock_parser, mock_store, mock_embedder):
    from src.ingestion.scheduler import sync_group
    mock_parser.fetch_history = AsyncMock(return_value=[])
    settings = make_settings()

    await sync_group("group1", mock_parser, mock_store, settings, mock_embedder)
    mock_store.upsert_messages.assert_not_called()


@pytest.mark.asyncio
async def test_sync_group_embedding_failure_nonfatal(mock_parser, mock_store, mock_embedder):
    from src.ingestion.scheduler import sync_group
    mock_embedder.embed_texts = AsyncMock(side_effect=Exception("Ollama down"))
    settings = make_settings()

    with patch("src.ingestion.scheduler.preprocess") as mock_pp:
        mock_pp.return_value = [make_processed(1, "hello")]
        await sync_group("group1", mock_parser, mock_store, settings, mock_embedder)

    mock_store.upsert_messages.assert_called_once()
    mock_store.upsert_chunks.assert_called()


@pytest.mark.asyncio
async def test_sync_all_groups_parallel(mock_parser, mock_store, mock_embedder):
    from src.ingestion.scheduler import sync_all_groups

    call_count = 0
    async def failing_resolve(group):
        nonlocal call_count
        call_count += 1
        if group == "group1":
            raise RuntimeError("boom")
        return (2, "Group2")

    mock_parser.resolve_group = AsyncMock(side_effect=failing_resolve)
    settings = make_settings(groups_list=["group1", "group2"])

    with patch("src.ingestion.scheduler.preprocess") as mock_pp:
        mock_pp.return_value = [make_processed(1, "hello")]
        await sync_all_groups(mock_parser, mock_store, settings, mock_embedder)

    # resolve_group: once per group for config flags, once per group for sync
    assert call_count == 4
    mock_store.apply_group_config_flags.assert_awaited_once_with([2])


# ── embed_orphan_chunks tests ──────────────────────────────────────────────


def make_orphan_store():
    store = AsyncMock()
    store._engine = MagicMock()
    return store


def make_orphan_embedder():
    embedder = AsyncMock()
    embedder.embed_texts = AsyncMock(return_value=[[0.1] * 1024, [0.2] * 1024])
    return embedder


def make_orphan_settings():
    settings = MagicMock()
    settings.embedding_batch_size = 256
    settings.embedding_model = "qwen3-embedding:0.6b"
    return settings


@pytest.mark.asyncio
async def test_embed_orphans_processes_batch():
    from src.ingestion.scheduler import embed_orphan_chunks

    store = make_orphan_store()
    store.get_chunks_without_embeddings = AsyncMock(side_effect=[
        [{"chunk_id": 1, "text": "hello"}, {"chunk_id": 2, "text": "world"}],
        [],
    ])
    store.upsert_chunk_embeddings = AsyncMock(return_value=2)

    embedder = make_orphan_embedder()
    settings = make_orphan_settings()

    embedded = await embed_orphan_chunks(store, embedder, settings)

    assert embedded == 2
    embedder.embed_texts.assert_called_once_with(["hello", "world"])
    store.upsert_chunk_embeddings.assert_called_once()


@pytest.mark.asyncio
async def test_embed_orphans_no_orphans():
    from src.ingestion.scheduler import embed_orphan_chunks

    store = make_orphan_store()
    store.get_chunks_without_embeddings = AsyncMock(return_value=[])

    embedder = make_orphan_embedder()
    settings = make_orphan_settings()

    embedded = await embed_orphan_chunks(store, embedder, settings)

    assert embedded == 0
    embedder.embed_texts.assert_not_called()


@pytest.mark.asyncio
async def test_embed_orphans_ollama_failure_non_fatal():
    from src.ingestion.scheduler import embed_orphan_chunks

    store = make_orphan_store()
    store.get_chunks_without_embeddings = AsyncMock(return_value=[
        {"chunk_id": 1, "text": "hello"},
    ])

    embedder = make_orphan_embedder()
    embedder.embed_texts = AsyncMock(side_effect=RuntimeError("Ollama down"))
    settings = make_orphan_settings()

    embedded = await embed_orphan_chunks(store, embedder, settings)

    assert embedded == 0


@pytest.mark.asyncio
async def test_embed_orphans_max_batches_limit():
    from src.ingestion.scheduler import embed_orphan_chunks

    store = make_orphan_store()
    store.get_chunks_without_embeddings = AsyncMock(return_value=[
        {"chunk_id": i, "text": f"text {i}"} for i in range(10)
    ])
    store.upsert_chunk_embeddings = AsyncMock(return_value=10)

    embedder = make_orphan_embedder()
    embedder.embed_texts = AsyncMock(return_value=[[0.1] * 1024] * 10)
    settings = make_orphan_settings()

    embedded = await embed_orphan_chunks(store, embedder, settings, max_batches=3)

    assert embedder.embed_texts.call_count == 3
