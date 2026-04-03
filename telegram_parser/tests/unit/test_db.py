"""Unit tests for database engine builder."""
from src.db import build_engine


def test_build_engine_returns_async_engine():
    engine = build_engine("postgresql+asyncpg://test:test@localhost:5432/test")
    assert engine is not None
    assert "asyncpg" in str(engine.url)


def test_build_engine_pool_settings():
    engine = build_engine("postgresql+asyncpg://test:test@localhost:5432/test")
    assert engine.pool.size() == 5
