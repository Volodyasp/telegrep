from datetime import datetime, timedelta

import structlog
from mcp.server.fastmcp import FastMCP
from pydantic import ValidationError
from sqlalchemy import text as sa_text
from sqlalchemy.ext.asyncio import AsyncEngine

from src.config import get_settings
from src.models import SearchRequest
from src.retrieval.searcher import Searcher

log = structlog.get_logger(__name__)

mcp = FastMCP("telegram-search")

_searcher: Searcher | None = None
_engine: AsyncEngine | None = None


def set_searcher(searcher: Searcher | None) -> None:
    global _searcher
    _searcher = searcher


def set_engine(engine: AsyncEngine | None) -> None:
    global _engine
    _engine = engine


def _require_engine() -> AsyncEngine:
    if _engine is None:
        raise RuntimeError("Database not initialized — service may still be starting up")
    return _engine


@mcp.tool()
async def search_telegram(
    query: str,
    top_k: int = 5,
    context_hours: float | None = None,
    group_ids: list[int] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[dict]:
    """
    Search messages using semantic similarity (meaning-based, not keyword-based).

    Best for: questions, topics, concepts where exact wording may vary.
    For exact names, URLs, or quoted phrases, use keyword_search instead.

    Results are multi-message chunks (grouped by conversation flow).
    Each result includes chunk_id — pass it to get_message_context for surrounding conversation.
    Synthesize a coherent answer from results — do NOT return raw list to user.

    Args:
        query: Search query in any natural language. Semantic search matches meaning, not just keywords.
        top_k: Number of result chunks (1–50, default 5).
        context_hours: Include surrounding messages ±N hours around each chunk.
        group_ids: Restrict search to specific group IDs (get IDs from list_groups).
        date_from: Start of date range (ISO 8601). Chunks that overlap this range are included.
        date_to: End of date range (ISO 8601). Overlap semantics: partial spans match.
    """
    if _searcher is None:
        raise RuntimeError("Searcher not initialized — service may still be starting up")

    settings = get_settings()
    if top_k <= 0:
        top_k = settings.mcp_default_top_k
    top_k = min(top_k, settings.mcp_max_top_k)

    parsed_date_from = datetime.fromisoformat(date_from) if date_from else None
    parsed_date_to = datetime.fromisoformat(date_to) if date_to else None

    try:
        request = SearchRequest(
            query=query, top_k=top_k,
            context_hours=context_hours, group_ids=group_ids,
            date_from=parsed_date_from, date_to=parsed_date_to,
        )
    except ValidationError as e:
        raise ValueError(f"Invalid search parameters: {e}") from e

    response = await _searcher.search(request)

    return [
        {
            "chunk_id": r.chunk_id,
            "group": r.group_name, "group_id": r.group_id,
            "date_from": r.date_from.isoformat(), "date_to": r.date_to.isoformat(),
            "message_count": r.message_count,
            "text": r.text, "score": r.score,
            "first_message_id": r.first_message_id,
            "context_messages": [
                {"date": cm.date.isoformat(), "author": cm.author_username or cm.author_name, "text": cm.text}
                for cm in r.context_messages
            ] if r.context_messages else [],
        }
        for r in response.results
    ]


@mcp.tool()
async def list_groups() -> list[dict]:
    """
    List all monitored Telegram groups with their metadata.

    Use this FIRST to discover what groups and data are available before searching.
    Returns group_id, group_name, message counts, date range, and sync status.
    """
    engine = _require_engine()

    async with engine.connect() as conn:
        result = await conn.execute(sa_text("""
            SELECT
                ic.group_id,
                ic.group_name,
                ic.total_messages,
                ic.last_synced_at,
                ic.is_deleted,
                COUNT(mc.id) AS chunk_count,
                MIN(mc.date_from) AS data_from,
                MAX(mc.date_to) AS data_to
            FROM ingestion_cursors ic
            LEFT JOIN message_chunks mc ON mc.group_id = ic.group_id
            GROUP BY ic.group_id, ic.group_name, ic.total_messages,
                     ic.last_synced_at, ic.is_deleted
            ORDER BY ic.total_messages DESC
        """))
        rows = result.fetchall()

    return [
        {
            "group_id": r[0],
            "group_name": r[1],
            "total_messages": r[2],
            "last_synced_at": r[3].isoformat() if r[3] else None,
            "is_deleted": r[4],
            "chunk_count": r[5],
            "data_from": r[6].isoformat() if r[6] else None,
            "data_to": r[7].isoformat() if r[7] else None,
        }
        for r in rows
    ]


@mcp.tool()
async def get_group_activity(group_id: int) -> dict:
    """
    Get activity summary for a specific Telegram group.

    Shows message volume over time, top authors, and data coverage.
    Use list_groups first to get valid group IDs.

    Args:
        group_id: The group ID to analyze (get from list_groups).
    """
    engine = _require_engine()

    async with engine.connect() as conn:
        # Group info
        r = await conn.execute(sa_text("""
            SELECT group_name, total_messages, last_synced_at
            FROM ingestion_cursors
            WHERE group_id = :gid AND is_deleted = FALSE
        """), {"gid": group_id})
        row = r.fetchone()
        if not row:
            raise ValueError(f"Group {group_id} not found or is deleted")

        group_name, total_messages, last_synced_at = row

        # Chunk stats
        r = await conn.execute(sa_text("""
            SELECT
                MIN(date_from) AS data_from,
                MAX(date_to) AS data_to,
                COUNT(*) AS chunk_count,
                COUNT(embedding) AS embedded_count
            FROM message_chunks WHERE group_id = :gid
        """), {"gid": group_id})
        chunk_row = r.fetchone()

        # Top authors
        r = await conn.execute(sa_text("""
            SELECT
                COALESCE(author_username, author_name, 'unknown') AS author,
                COUNT(*) AS message_count
            FROM telegram_messages WHERE group_id = :gid
            GROUP BY COALESCE(author_username, author_name, 'unknown')
            ORDER BY message_count DESC
            LIMIT 10
        """), {"gid": group_id})
        top_authors = [{"author": row[0], "message_count": row[1]} for row in r.fetchall()]

        # Monthly volume
        r = await conn.execute(sa_text("""
            SELECT
                date_trunc('month', date) AS month,
                COUNT(*) AS message_count
            FROM telegram_messages WHERE group_id = :gid
            GROUP BY date_trunc('month', date)
            ORDER BY month DESC
            LIMIT 12
        """), {"gid": group_id})
        monthly = [{"month": row[0].isoformat(), "message_count": row[1]} for row in r.fetchall()]

    chunk_total = chunk_row[2] if chunk_row else 0
    embedded = chunk_row[3] if chunk_row else 0

    return {
        "group_id": group_id,
        "group_name": group_name,
        "total_messages": total_messages,
        "last_synced_at": last_synced_at.isoformat() if last_synced_at else None,
        "data_from": chunk_row[0].isoformat() if chunk_row and chunk_row[0] else None,
        "data_to": chunk_row[1].isoformat() if chunk_row and chunk_row[1] else None,
        "chunk_count": chunk_total,
        "embedding_coverage_pct": round(embedded / chunk_total * 100, 1) if chunk_total > 0 else 0,
        "top_authors": top_authors,
        "monthly_volume": monthly,
    }


@mcp.tool()
async def keyword_search(
    query: str,
    top_k: int = 10,
    group_ids: list[int] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[dict]:
    """
    Search messages by exact keywords using full-text search (not semantic).

    Use for: exact names, usernames, URLs, specific terms, quoted phrases.
    Supports natural syntax: "exact phrase", OR, -exclude. Words are AND by default.

    Use search_telegram instead for meaning-based queries where exact words may differ.

    Args:
        query: Keywords to search for. Supports: AND (default), OR, "exact phrase", -exclude.
        top_k: Number of result chunks (1-50, default 10).
        group_ids: Restrict to specific group IDs (get IDs from list_groups).
        date_from: Start of date range (ISO 8601).
        date_to: End of date range (ISO 8601).
    """
    engine = _require_engine()

    if not query or not query.strip():
        raise ValueError("Query must not be empty")

    settings = get_settings()
    top_k = max(1, min(top_k, settings.mcp_max_top_k))

    filters = ["mc.text_vector @@ websearch_to_tsquery('simple', :query)", "ic.is_deleted = FALSE"]
    params: dict = {"query": query.strip(), "limit": top_k}

    if group_ids:
        filters.append("mc.group_id = ANY(:group_ids)")
        params["group_ids"] = group_ids

    parsed_date_from = datetime.fromisoformat(date_from) if date_from else None
    parsed_date_to = datetime.fromisoformat(date_to) if date_to else None

    if parsed_date_from and parsed_date_to:
        filters.append("mc.date_to >= :date_from AND mc.date_from <= :date_to")
        params["date_from"] = parsed_date_from
        params["date_to"] = parsed_date_to
    elif parsed_date_from:
        filters.append("mc.date_to >= :date_from")
        params["date_from"] = parsed_date_from
    elif parsed_date_to:
        filters.append("mc.date_from <= :date_to")
        params["date_to"] = parsed_date_to

    where_clause = " AND ".join(filters)

    async with engine.connect() as conn:
        result = await conn.execute(sa_text(f"""
            SELECT
                mc.id AS chunk_id,
                mc.group_id,
                mc.group_name,
                mc.first_message_id,
                mc.last_message_id,
                mc.message_count,
                mc.date_from,
                mc.date_to,
                mc.text,
                ts_rank(mc.text_vector, websearch_to_tsquery('simple', :query)) AS rank
            FROM message_chunks mc
            INNER JOIN ingestion_cursors ic ON ic.group_id = mc.group_id
            WHERE {where_clause}
            ORDER BY rank DESC
            LIMIT :limit
        """), params)
        rows = result.fetchall()

    return [
        {
            "chunk_id": r[0],
            "group_id": r[1],
            "group_name": r[2],
            "first_message_id": r[3],
            "last_message_id": r[4],
            "date_from": r[6].isoformat() if r[6] else None,
            "date_to": r[7].isoformat() if r[7] else None,
            "message_count": r[5],
            "text": r[8],
            "rank": round(float(r[9]), 6),
        }
        for r in rows
    ]


@mcp.tool()
async def get_message_context(
    chunk_id: int,
    hours_before: float = 2.0,
    hours_after: float = 2.0,
    max_messages: int = 100,
) -> dict:
    """
    Get surrounding conversation context for a specific chunk.

    Use after search_telegram or keyword_search to see the full conversation
    around an interesting result. Returns chronological messages with authors.

    Args:
        chunk_id: The chunk ID from a search result.
        hours_before: Hours of messages to include before the chunk (default 2).
        hours_after: Hours of messages to include after the chunk (default 2).
        max_messages: Maximum messages to return (default 100).
    """
    engine = _require_engine()

    async with engine.connect() as conn:
        # Fetch chunk metadata
        r = await conn.execute(sa_text("""
            SELECT group_id, group_name, date_from, date_to, text
            FROM message_chunks WHERE id = :chunk_id
        """), {"chunk_id": chunk_id})
        chunk = r.fetchone()

        if not chunk:
            raise ValueError(f"Chunk not found: {chunk_id}")

        group_id, group_name, date_from, date_to, chunk_text = chunk
        window_start = date_from - timedelta(hours=hours_before)
        window_end = date_to + timedelta(hours=hours_after)

        # Fetch surrounding messages
        r = await conn.execute(sa_text("""
            SELECT message_id, date, author_username, author_name, text
            FROM telegram_messages
            WHERE group_id = :group_id
              AND date BETWEEN :window_start AND :window_end
            ORDER BY date
            LIMIT :limit
        """), {
            "group_id": group_id,
            "window_start": window_start,
            "window_end": window_end,
            "limit": max_messages,
        })
        messages = r.fetchall()

    return {
        "chunk_id": chunk_id,
        "group_id": group_id,
        "group_name": group_name,
        "chunk_date_from": date_from.isoformat(),
        "chunk_date_to": date_to.isoformat(),
        "chunk_text": chunk_text,
        "window_start": window_start.isoformat(),
        "window_end": window_end.isoformat(),
        "messages": [
            {
                "message_id": m[0],
                "date": m[1].isoformat(),
                "author": m[2] or m[3] or "unknown",
                "text": m[4],
            }
            for m in messages
        ],
    }
