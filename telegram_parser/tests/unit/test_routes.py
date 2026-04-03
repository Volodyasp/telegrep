"""Unit tests for the FastAPI routes."""
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.models import SearchResponse, SearchResult
from src.retrieval.routes import router


def make_app(searcher=None, engine=None, store=None, settings=None, embedder=None) -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    app.state.searcher = searcher
    app.state.engine = engine or MagicMock()
    app.state.store = store or MagicMock()
    app.state.settings = settings or MagicMock()
    app.state.embedder = embedder
    return app


def make_search_response() -> SearchResponse:
    return SearchResponse(
        query="test",
        results=[
            SearchResult(
                chunk_id=1, group_id=1, group_name="g",
                first_message_id=10, last_message_id=15, message_count=5,
                date_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
                date_to=datetime(2024, 1, 1, 1, 0, tzinfo=timezone.utc),
                text="chunk result", score=0.9,
            )
        ],
        total_retrieved=1, total_returned=1, latency_ms=5.0,
    )


def test_post_search_returns_results():
    mock_searcher = MagicMock()
    mock_searcher.search = AsyncMock(return_value=make_search_response())
    app = make_app(searcher=mock_searcher)
    client = TestClient(app)
    resp = client.post("/search", json={"query": "test", "top_k": 5})
    assert resp.status_code == 200
    assert resp.json()["total_returned"] == 1


def test_post_search_runtime_error_returns_503():
    mock_searcher = MagicMock()
    mock_searcher.search = AsyncMock(side_effect=RuntimeError("unavailable"))
    app = make_app(searcher=mock_searcher)
    client = TestClient(app)
    resp = client.post("/search", json={"query": "test"})
    assert resp.status_code == 503


def test_get_health_returns_ok():
    mock_conn = AsyncMock()
    mock_conn.execute = AsyncMock()
    mock_cm = AsyncMock()
    mock_cm.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_cm.__aexit__ = AsyncMock(return_value=False)
    mock_engine = MagicMock()
    mock_engine.connect = MagicMock(return_value=mock_cm)

    mock_store = MagicMock()
    mock_store.get_stats = AsyncMock(return_value={"total_messages": 100, "groups_tracked": 2, "last_sync_at": None})
    mock_store.get_chunk_embedding_stats = AsyncMock(return_value={"total": 50, "embedded": 40, "coverage_pct": 80.0})

    mock_embedder = AsyncMock()
    mock_embedder.health_check = AsyncMock(return_value=True)

    app = make_app(engine=mock_engine, store=mock_store, embedder=mock_embedder)
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_get_health_broken_db_returns_degraded():
    mock_cm = AsyncMock()
    mock_cm.__aenter__ = AsyncMock(side_effect=Exception("connection refused"))
    mock_cm.__aexit__ = AsyncMock(return_value=False)
    mock_engine = MagicMock()
    mock_engine.connect = MagicMock(return_value=mock_cm)

    app = make_app(engine=mock_engine)
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "degraded"
