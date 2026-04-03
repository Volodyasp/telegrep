"""Unit tests for the vector searcher (chunk-based)."""
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.models import SearchRequest, SearchResult


def make_chunk_candidate(chunk_id: int, text: str, score: float, group_id: int = 1) -> dict:
    return {
        "chunk_id": chunk_id, "group_id": group_id, "group_name": "test_group",
        "first_message_id": chunk_id * 10, "last_message_id": chunk_id * 10 + 5,
        "message_count": 5, "date_from": datetime(2024, 1, 1, tzinfo=timezone.utc),
        "date_to": datetime(2024, 1, 1, 1, 0, tzinfo=timezone.utc),
        "text": text, "score": score,
    }


@pytest.fixture
def mock_embedder():
    e = AsyncMock()
    e.embed_query = AsyncMock(return_value=[0.1] * 1024)
    return e


@pytest.mark.asyncio
async def test_search_returns_top_k(mock_embedder):
    from src.retrieval.searcher import Searcher
    candidates = [make_chunk_candidate(1, "high", 0.9), make_chunk_candidate(2, "med", 0.5)]
    searcher = Searcher(MagicMock(), mock_embedder)
    searcher._vector_search = AsyncMock(return_value=candidates)
    searcher._keyword_search = AsyncMock(return_value=[])

    response = await searcher.search(SearchRequest(query="test", top_k=1))
    assert response.total_returned == 1
    assert response.results[0].chunk_id == 1


@pytest.mark.asyncio
async def test_search_empty_results(mock_embedder):
    from src.retrieval.searcher import Searcher
    searcher = Searcher(MagicMock(), mock_embedder)
    searcher._vector_search = AsyncMock(return_value=[])
    searcher._keyword_search = AsyncMock(return_value=[])
    response = await searcher.search(SearchRequest(query="nope"))
    assert response.results == []


@pytest.mark.asyncio
async def test_search_empty_query(mock_embedder):
    from src.retrieval.searcher import Searcher
    searcher = Searcher(MagicMock(), mock_embedder)
    response = await searcher.search(SearchRequest(query="   "))
    assert response.total_retrieved == 0
    mock_embedder.embed_query.assert_not_called()


@pytest.mark.asyncio
async def test_search_calls_embedder(mock_embedder):
    from src.retrieval.searcher import Searcher
    searcher = Searcher(MagicMock(), mock_embedder)
    searcher._vector_search = AsyncMock(return_value=[])
    searcher._keyword_search = AsyncMock(return_value=[])
    await searcher.search(SearchRequest(query="semantic"))
    mock_embedder.embed_query.assert_called_once_with("semantic")


@pytest.mark.asyncio
async def test_search_result_has_chunk_fields(mock_embedder):
    from src.retrieval.searcher import Searcher
    candidates = [make_chunk_candidate(1, "msg", 0.9)]
    searcher = Searcher(MagicMock(), mock_embedder)
    searcher._vector_search = AsyncMock(return_value=candidates)
    searcher._keyword_search = AsyncMock(return_value=[])

    response = await searcher.search(SearchRequest(query="test"))
    r = response.results[0]
    assert r.chunk_id == 1
    assert r.first_message_id == 10
    assert r.last_message_id == 15
    assert r.message_count == 5


@pytest.mark.asyncio
async def test_search_context_failure_graceful(mock_embedder):
    from src.retrieval.searcher import Searcher
    candidates = [make_chunk_candidate(1, "msg", 0.9)]
    searcher = Searcher(MagicMock(), mock_embedder)
    searcher._vector_search = AsyncMock(return_value=candidates)
    searcher._keyword_search = AsyncMock(return_value=[])
    searcher._enrich_with_context = AsyncMock(side_effect=Exception("DB down"))

    response = await searcher.search(SearchRequest(query="test", context_hours=2.0))
    assert response.total_returned == 1


# ── RRF fusion tests ──


def test_fuse_rrf_combines_both_lists():
    from src.retrieval.searcher import Searcher
    searcher = Searcher(MagicMock(), MagicMock())

    vector = [make_chunk_candidate(1, "both", 0.9), make_chunk_candidate(2, "vec only", 0.5)]
    keyword = [make_chunk_candidate(1, "both", 0.08), make_chunk_candidate(3, "kw only", 0.05)]

    fused = searcher._fuse_rrf(vector, keyword)

    ids = [c["chunk_id"] for c in fused]
    assert ids[0] == 1  # in both lists → highest RRF score
    assert len(fused) == 3  # 3 unique chunk_ids


def test_fuse_rrf_deduplicates_by_chunk_id():
    from src.retrieval.searcher import Searcher
    searcher = Searcher(MagicMock(), MagicMock(), recency_boost_scale=0.0)

    vector = [make_chunk_candidate(1, "dup", 0.9)]
    keyword = [make_chunk_candidate(1, "dup", 0.08)]

    fused = searcher._fuse_rrf(vector, keyword)
    assert len(fused) == 1
    # Combined RRF score = 1/(60+1) + 1/(60+1) = 2/61
    expected = 2.0 / 61
    assert abs(fused[0]["score"] - expected) < 1e-6


def test_fuse_rrf_vector_only():
    from src.retrieval.searcher import Searcher
    searcher = Searcher(MagicMock(), MagicMock(), recency_boost_scale=0.0)

    vector = [make_chunk_candidate(1, "v1", 0.9), make_chunk_candidate(2, "v2", 0.5)]
    keyword = []

    fused = searcher._fuse_rrf(vector, keyword)
    assert len(fused) == 2
    assert fused[0]["chunk_id"] == 1
    # Single-term: 1/(60+1)
    assert abs(fused[0]["score"] - 1.0 / 61) < 1e-6


def test_fuse_rrf_keyword_only():
    from src.retrieval.searcher import Searcher
    searcher = Searcher(MagicMock(), MagicMock())

    vector = []
    keyword = [make_chunk_candidate(1, "k1", 0.08)]

    fused = searcher._fuse_rrf(vector, keyword)
    assert len(fused) == 1
    assert fused[0]["chunk_id"] == 1


def test_fuse_rrf_both_empty():
    from src.retrieval.searcher import Searcher
    searcher = Searcher(MagicMock(), MagicMock())
    assert searcher._fuse_rrf([], []) == []


# ── Keyword search tests ──


@pytest.mark.asyncio
async def test_keyword_search_returns_candidates(mock_embedder):
    from src.retrieval.searcher import Searcher

    mock_conn = AsyncMock()
    mock_cm = AsyncMock()
    mock_cm.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_cm.__aexit__ = AsyncMock(return_value=False)
    mock_engine = MagicMock()
    mock_engine.connect = MagicMock(return_value=mock_cm)

    mock_result = MagicMock()
    mock_result.fetchall.return_value = [
        (42, 1, "test_group", 100, 105, 5,
         datetime(2024, 1, 1, tzinfo=timezone.utc),
         datetime(2024, 1, 1, 1, 0, tzinfo=timezone.utc),
         "hello world", 0.075),
    ]
    mock_conn.execute = AsyncMock(return_value=mock_result)

    searcher = Searcher(mock_engine, mock_embedder)
    request = SearchRequest(query="hello")
    results = await searcher._keyword_search("hello", request)

    assert len(results) == 1
    assert results[0]["chunk_id"] == 42
    assert results[0]["score"] == 0.075


@pytest.mark.asyncio
async def test_keyword_search_empty_query(mock_embedder):
    from src.retrieval.searcher import Searcher
    searcher = Searcher(MagicMock(), mock_embedder)
    request = SearchRequest(query="   ")
    results = await searcher._keyword_search("   ", request)
    assert results == []


# ── Hybrid search tests ──


@pytest.mark.asyncio
async def test_search_runs_both_searches(mock_embedder):
    from src.retrieval.searcher import Searcher

    vec_candidates = [make_chunk_candidate(1, "vec", 0.9)]
    kw_candidates = [make_chunk_candidate(2, "kw", 0.08)]

    searcher = Searcher(MagicMock(), mock_embedder)
    searcher._vector_search = AsyncMock(return_value=vec_candidates)
    searcher._keyword_search = AsyncMock(return_value=kw_candidates)

    response = await searcher.search(SearchRequest(query="test"))

    searcher._vector_search.assert_called_once()
    searcher._keyword_search.assert_called_once()
    assert response.total_retrieved == 2  # both candidates fused


@pytest.mark.asyncio
async def test_search_keyword_failure_graceful(mock_embedder):
    from src.retrieval.searcher import Searcher

    vec_candidates = [make_chunk_candidate(1, "vec", 0.9)]

    searcher = Searcher(MagicMock(), mock_embedder)
    searcher._vector_search = AsyncMock(return_value=vec_candidates)
    searcher._keyword_search = AsyncMock(side_effect=Exception("tsvector error"))

    response = await searcher.search(SearchRequest(query="test"))

    assert response.total_returned == 1
    assert response.results[0].chunk_id == 1


@pytest.mark.asyncio
async def test_search_hybrid_boosts_dual_match(mock_embedder):
    from src.retrieval.searcher import Searcher

    # chunk 1 appears in both, chunk 2 only in vector, chunk 3 only in keyword
    vec_candidates = [make_chunk_candidate(1, "both", 0.9), make_chunk_candidate(2, "vec only", 0.5)]
    kw_candidates = [make_chunk_candidate(3, "kw only", 0.08), make_chunk_candidate(1, "both", 0.07)]

    searcher = Searcher(MagicMock(), mock_embedder)
    searcher._vector_search = AsyncMock(return_value=vec_candidates)
    searcher._keyword_search = AsyncMock(return_value=kw_candidates)

    response = await searcher.search(SearchRequest(query="test", top_k=3))

    assert response.results[0].chunk_id == 1  # dual match ranks first


def test_fuse_rrf_recency_boosts_newer():
    """Newer chunk with same rank should score higher than older one."""
    from src.retrieval.searcher import Searcher
    from unittest.mock import MagicMock, AsyncMock
    from datetime import datetime, timezone, timedelta

    searcher = Searcher(engine=MagicMock(), embedder=AsyncMock(), top_k_retrieval=50)

    now = datetime.now(timezone.utc)
    old_date = now - timedelta(days=365)
    new_date = now - timedelta(days=7)

    vector = [
        {"chunk_id": 1, "group_id": 1, "group_name": "g", "first_message_id": 1, "last_message_id": 1,
         "message_count": 1, "date_from": old_date, "date_to": old_date, "text": "old", "score": 0.9},
        {"chunk_id": 2, "group_id": 1, "group_name": "g", "first_message_id": 2, "last_message_id": 2,
         "message_count": 1, "date_from": new_date, "date_to": new_date, "text": "new", "score": 0.85},
    ]
    keyword = []

    results = searcher._fuse_rrf(vector, keyword)
    assert results[0]["chunk_id"] == 2, "Newer chunk should rank first due to recency boost"


def test_fuse_rrf_recency_no_negative_boost():
    """Very old chunks should not get penalized below their RRF score (floor = 1.0 multiplier)."""
    from src.retrieval.searcher import Searcher
    from unittest.mock import MagicMock, AsyncMock
    from datetime import datetime, timezone

    searcher = Searcher(engine=MagicMock(), embedder=AsyncMock(), top_k_retrieval=50)

    very_old = datetime(2020, 1, 1, tzinfo=timezone.utc)

    vector = [
        {"chunk_id": 1, "group_id": 1, "group_name": "g", "first_message_id": 1, "last_message_id": 1,
         "message_count": 1, "date_from": very_old, "date_to": very_old, "text": "ancient", "score": 0.9},
    ]

    results = searcher._fuse_rrf(vector, [])
    base_rrf = 1.0 / (60 + 1)
    assert results[0]["score"] >= base_rrf


def test_fuse_rrf_recency_disabled_when_zero():
    """With recency_boost_scale=0, order is pure RRF (same as before)."""
    from src.retrieval.searcher import Searcher
    from unittest.mock import MagicMock, AsyncMock
    from datetime import datetime, timezone, timedelta

    searcher = Searcher(engine=MagicMock(), embedder=AsyncMock(), top_k_retrieval=50, recency_boost_scale=0.0)

    now = datetime.now(timezone.utc)

    vector = [
        {"chunk_id": 1, "group_id": 1, "group_name": "g", "first_message_id": 1, "last_message_id": 1,
         "message_count": 1, "date_from": now - timedelta(days=365), "date_to": now - timedelta(days=365),
         "text": "old", "score": 0.9},
        {"chunk_id": 2, "group_id": 1, "group_name": "g", "first_message_id": 2, "last_message_id": 2,
         "message_count": 1, "date_from": now - timedelta(days=1), "date_to": now - timedelta(days=1),
         "text": "new", "score": 0.85},
    ]

    results = searcher._fuse_rrf(vector, [])
    assert results[0]["chunk_id"] == 1  # Pure RRF: rank 1 beats rank 2


@pytest.mark.asyncio
async def test_search_keyword_only_when_no_embedder():
    """Searcher with embedder=None should return keyword-only results."""
    from src.retrieval.searcher import Searcher
    from unittest.mock import MagicMock, AsyncMock, patch
    from datetime import datetime, timezone

    mock_engine = MagicMock()
    searcher = Searcher(engine=mock_engine, embedder=None, top_k_retrieval=50, recency_boost_scale=0.0)

    now = datetime.now(timezone.utc)
    keyword_results = [
        {"chunk_id": 1, "group_id": 1, "group_name": "g", "first_message_id": 1, "last_message_id": 1,
         "message_count": 1, "date_from": now, "date_to": now, "text": "hello world", "score": 0.5},
    ]

    with patch.object(searcher, "_keyword_search", new_callable=AsyncMock, return_value=keyword_results):
        from src.models import SearchRequest
        result = await searcher.search(SearchRequest(query="hello", top_k=5))

    assert len(result.results) == 1
    assert result.results[0].text == "hello world"


@pytest.mark.asyncio
async def test_search_keyword_only_empty_query():
    """Searcher with embedder=None should handle empty queries."""
    from src.retrieval.searcher import Searcher
    from unittest.mock import MagicMock

    searcher = Searcher(engine=MagicMock(), embedder=None, top_k_retrieval=50)

    from src.models import SearchRequest
    result = await searcher.search(SearchRequest(query="   ", top_k=5))

    assert len(result.results) == 0
