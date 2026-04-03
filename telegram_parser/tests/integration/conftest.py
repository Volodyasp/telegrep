"""Integration test fixtures using testcontainers for pgvector."""
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from testcontainers.postgres import PostgresContainer

SCHEMA_PATH = Path(__file__).parent.parent.parent / "migrations" / "0001-initial-schema.sql"
POSTGRES_IMAGE = "pgvector/pgvector:pg16"


@pytest.fixture(scope="session")
def pg_container():
    with PostgresContainer(POSTGRES_IMAGE, driver="asyncpg") as pg:
        yield pg


@pytest_asyncio.fixture
async def db_engine(pg_container) -> AsyncEngine:
    from src.db import build_engine

    engine = build_engine(pg_container.get_connection_url())

    schema_sql = SCHEMA_PATH.read_text()
    async with engine.begin() as conn:
        for statement in schema_sql.split(";"):
            stmt = statement.strip()
            if stmt:
                await conn.execute(text(stmt))

    yield engine
    await engine.dispose()
