"""Unit tests for the MCP tools layer."""
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.models import SearchResponse, SearchResult


def make_search_response(n: int = 2) -> SearchResponse:
    results = [
        SearchResult(
            chunk_id=i, group_id=1, group_name="test",
            first_message_id=i * 10, last_message_id=i * 10 + 5,
            message_count=5,
            date_from=datetime(2024, 1, i, tzinfo=timezone.utc),
            date_to=datetime(2024, 1, i, 1, 0, tzinfo=timezone.utc),
            text=f"chunk text {i}", score=0.9 - i * 0.1,
        )
        for i in range(1, n + 1)
    ]
    return SearchResponse(query="test", results=results, total_retrieved=n, total_returned=n, latency_ms=10.0)


def make_mock_engine():
    mock_conn = AsyncMock()
    mock_cm = AsyncMock()
    mock_cm.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_cm.__aexit__ = AsyncMock(return_value=False)
    mock_engine = MagicMock()
    mock_engine.connect = MagicMock(return_value=mock_cm)
    return mock_engine, mock_conn


@pytest.fixture(autouse=True)
def cleanup_globals():
    from src.mcp.tools import set_engine, set_searcher
    yield
    set_searcher(None)
    set_engine(None)


@pytest.mark.asyncio
async def test_search_telegram_returns_formatted_results():
    from src.mcp.tools import search_telegram, set_searcher
    mock_searcher = AsyncMock()
    mock_searcher.search = AsyncMock(return_value=make_search_response(2))
    set_searcher(mock_searcher)

    mock_settings = MagicMock()
    mock_settings.mcp_default_top_k = 5
    mock_settings.mcp_max_top_k = 20

    with patch("src.mcp.tools.get_settings", return_value=mock_settings):
        result = await search_telegram(query="test", top_k=2)

    assert len(result) == 2
    assert "date_from" in result[0]
    assert "message_count" in result[0]
    assert "first_message_id" in result[0]


@pytest.mark.asyncio
async def test_search_telegram_with_date_range():
    from src.mcp.tools import search_telegram, set_searcher
    mock_searcher = AsyncMock()
    mock_searcher.search = AsyncMock(return_value=make_search_response(1))
    set_searcher(mock_searcher)

    mock_settings = MagicMock()
    mock_settings.mcp_default_top_k = 5
    mock_settings.mcp_max_top_k = 20

    with patch("src.mcp.tools.get_settings", return_value=mock_settings):
        await search_telegram(query="test", date_from="2024-01-01", date_to="2024-12-31")

    call_args = mock_searcher.search.call_args[0][0]
    assert call_args.date_from is not None
    assert call_args.date_to is not None


@pytest.mark.asyncio
async def test_search_telegram_none_searcher_raises():
    from src.mcp.tools import search_telegram, set_searcher
    set_searcher(None)
    with pytest.raises(RuntimeError, match="Searcher not initialized"):
        await search_telegram(query="test")


@pytest.mark.asyncio
async def test_top_k_clamped_to_max():
    from src.mcp.tools import search_telegram, set_searcher
    mock_searcher = AsyncMock()
    mock_searcher.search = AsyncMock(return_value=make_search_response(2))
    set_searcher(mock_searcher)

    mock_settings = MagicMock()
    mock_settings.mcp_default_top_k = 5
    mock_settings.mcp_max_top_k = 10

    with patch("src.mcp.tools.get_settings", return_value=mock_settings):
        await search_telegram(query="test", top_k=100)

    call_args = mock_searcher.search.call_args[0][0]
    assert call_args.top_k == 10


@pytest.mark.asyncio
async def test_search_telegram_includes_chunk_id():
    from src.mcp.tools import search_telegram, set_searcher
    mock_searcher = AsyncMock()
    mock_searcher.search = AsyncMock(return_value=make_search_response(1))
    set_searcher(mock_searcher)

    mock_settings = MagicMock()
    mock_settings.mcp_default_top_k = 5
    mock_settings.mcp_max_top_k = 20

    with patch("src.mcp.tools.get_settings", return_value=mock_settings):
        result = await search_telegram(query="test", top_k=1)

    assert "chunk_id" in result[0]
    assert result[0]["chunk_id"] == 1


# ── list_groups tests ──


@pytest.mark.asyncio
async def test_list_groups_returns_formatted_groups():
    from src.mcp.tools import list_groups, set_engine
    engine, conn = make_mock_engine()
    set_engine(engine)

    mock_result = MagicMock()
    mock_result.fetchall.return_value = [
        (123, "test_group", 500, datetime(2024, 1, 1, tzinfo=timezone.utc), False, 50,
         datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2024, 6, 1, tzinfo=timezone.utc)),
    ]
    conn.execute = AsyncMock(return_value=mock_result)

    result = await list_groups()

    assert len(result) == 1
    assert result[0]["group_id"] == 123
    assert result[0]["group_name"] == "test_group"
    assert result[0]["total_messages"] == 500
    assert result[0]["chunk_count"] == 50
    assert result[0]["is_deleted"] is False
    assert result[0]["data_from"] is not None


@pytest.mark.asyncio
async def test_list_groups_engine_not_initialized():
    from src.mcp.tools import list_groups
    with pytest.raises(RuntimeError, match="Database not initialized"):
        await list_groups()


# ── get_group_activity tests ──


@pytest.mark.asyncio
async def test_get_group_activity_returns_summary():
    from src.mcp.tools import get_group_activity, set_engine
    engine, conn = make_mock_engine()
    set_engine(engine)

    # Mock 4 sequential queries
    group_result = MagicMock()
    group_result.fetchone.return_value = ("test_group", 500, datetime(2024, 1, 1, tzinfo=timezone.utc))

    chunk_result = MagicMock()
    chunk_result.fetchone.return_value = (
        datetime(2024, 1, 1, tzinfo=timezone.utc),
        datetime(2024, 6, 1, tzinfo=timezone.utc),
        50, 48,
    )

    authors_result = MagicMock()
    authors_result.fetchall.return_value = [("alice", 100), ("bob", 50)]

    monthly_result = MagicMock()
    monthly_result.fetchall.return_value = [
        (datetime(2024, 6, 1, tzinfo=timezone.utc), 200),
        (datetime(2024, 5, 1, tzinfo=timezone.utc), 150),
    ]

    conn.execute = AsyncMock(side_effect=[group_result, chunk_result, authors_result, monthly_result])

    result = await get_group_activity(group_id=123)

    assert result["group_name"] == "test_group"
    assert result["total_messages"] == 500
    assert result["chunk_count"] == 50
    assert result["embedding_coverage_pct"] == 96.0
    assert len(result["top_authors"]) == 2
    assert result["top_authors"][0]["author"] == "alice"
    assert len(result["monthly_volume"]) == 2


@pytest.mark.asyncio
async def test_get_group_activity_group_not_found():
    from src.mcp.tools import get_group_activity, set_engine
    engine, conn = make_mock_engine()
    set_engine(engine)

    mock_result = MagicMock()
    mock_result.fetchone.return_value = None
    conn.execute = AsyncMock(return_value=mock_result)

    with pytest.raises(ValueError, match="Group 999 not found"):
        await get_group_activity(group_id=999)


@pytest.mark.asyncio
async def test_get_group_activity_engine_not_initialized():
    from src.mcp.tools import get_group_activity
    with pytest.raises(RuntimeError, match="Database not initialized"):
        await get_group_activity(group_id=1)


# ── keyword_search tests ──


@pytest.mark.asyncio
async def test_keyword_search_returns_results():
    from src.mcp.tools import keyword_search, set_engine
    engine, conn = make_mock_engine()
    set_engine(engine)

    mock_result = MagicMock()
    mock_result.fetchall.return_value = [
        (42, 1, "test_group", 100, 105, 5,
         datetime(2024, 1, 1, tzinfo=timezone.utc),
         datetime(2024, 1, 1, 1, 0, tzinfo=timezone.utc),
         "hello world message", 0.075),
    ]
    conn.execute = AsyncMock(return_value=mock_result)

    mock_settings = MagicMock()
    mock_settings.mcp_max_top_k = 50

    with patch("src.mcp.tools.get_settings", return_value=mock_settings):
        result = await keyword_search(query="hello")

    assert len(result) == 1
    assert result[0]["chunk_id"] == 42
    assert result[0]["text"] == "hello world message"
    assert result[0]["rank"] == 0.075


@pytest.mark.asyncio
async def test_keyword_search_empty_query_raises():
    from src.mcp.tools import keyword_search, set_engine
    engine, _ = make_mock_engine()
    set_engine(engine)

    mock_settings = MagicMock()
    mock_settings.mcp_max_top_k = 50

    with patch("src.mcp.tools.get_settings", return_value=mock_settings):
        with pytest.raises(ValueError, match="Query must not be empty"):
            await keyword_search(query="  ")


@pytest.mark.asyncio
async def test_keyword_search_engine_not_initialized():
    from src.mcp.tools import keyword_search
    with pytest.raises(RuntimeError, match="Database not initialized"):
        await keyword_search(query="test")


@pytest.mark.asyncio
async def test_keyword_search_top_k_clamped():
    from src.mcp.tools import keyword_search, set_engine
    engine, conn = make_mock_engine()
    set_engine(engine)

    mock_result = MagicMock()
    mock_result.fetchall.return_value = []
    conn.execute = AsyncMock(return_value=mock_result)

    mock_settings = MagicMock()
    mock_settings.mcp_max_top_k = 10

    with patch("src.mcp.tools.get_settings", return_value=mock_settings):
        await keyword_search(query="test", top_k=100)

    # Verify the LIMIT param was clamped
    call_params = conn.execute.call_args[0][1]
    assert call_params["limit"] == 10


# ── get_message_context tests ──


@pytest.mark.asyncio
async def test_get_message_context_returns_messages():
    from src.mcp.tools import get_message_context, set_engine
    engine, conn = make_mock_engine()
    set_engine(engine)

    chunk_result = MagicMock()
    chunk_result.fetchone.return_value = (
        1, "test_group",
        datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc),
        datetime(2024, 1, 1, 13, 0, tzinfo=timezone.utc),
        "chunk text here",
    )

    messages_result = MagicMock()
    messages_result.fetchall.return_value = [
        (100, datetime(2024, 1, 1, 11, 0, tzinfo=timezone.utc), "alice", None, "earlier message"),
        (101, datetime(2024, 1, 1, 12, 30, tzinfo=timezone.utc), None, "Bob", "chunk message"),
        (102, datetime(2024, 1, 1, 14, 0, tzinfo=timezone.utc), "charlie", None, "later message"),
    ]

    conn.execute = AsyncMock(side_effect=[chunk_result, messages_result])

    result = await get_message_context(chunk_id=42)

    assert result["chunk_id"] == 42
    assert result["group_name"] == "test_group"
    assert len(result["messages"]) == 3
    assert result["messages"][0]["author"] == "alice"
    assert result["messages"][1]["author"] == "Bob"


@pytest.mark.asyncio
async def test_get_message_context_chunk_not_found():
    from src.mcp.tools import get_message_context, set_engine
    engine, conn = make_mock_engine()
    set_engine(engine)

    mock_result = MagicMock()
    mock_result.fetchone.return_value = None
    conn.execute = AsyncMock(return_value=mock_result)

    with pytest.raises(ValueError, match="Chunk not found: 999"):
        await get_message_context(chunk_id=999)


@pytest.mark.asyncio
async def test_get_message_context_engine_not_initialized():
    from src.mcp.tools import get_message_context
    with pytest.raises(RuntimeError, match="Database not initialized"):
        await get_message_context(chunk_id=1)
