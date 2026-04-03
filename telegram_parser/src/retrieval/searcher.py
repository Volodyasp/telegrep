from __future__ import annotations

import asyncio
import math
import time
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

if TYPE_CHECKING:
    from src.ingestion.embedder import OllamaEmbedder

from src.models import ContextMessage, SearchRequest, SearchResponse, SearchResult

log = structlog.get_logger(__name__)


class Searcher:
    def __init__(self, engine: AsyncEngine, embedder: OllamaEmbedder | None, top_k_retrieval: int = 50, recency_boost_scale: float = 0.3) -> None:
        self._engine = engine
        self._embedder = embedder
        self._default_top_k_retrieval = top_k_retrieval
        self._recency_boost_scale = recency_boost_scale

    async def search(self, request: SearchRequest) -> SearchResponse:
        t0 = time.monotonic()
        query_text = request.query.strip()

        if not query_text:
            return SearchResponse(query=request.query, results=[], total_retrieved=0, total_returned=0, latency_ms=0)

        if self._embedder is not None:
            query_vector = await self._embedder.embed_query(query_text)

            # Run vector and keyword searches concurrently
            vector_result, keyword_result = await asyncio.gather(
                self._vector_search(query_vector, request),
                self._keyword_search(query_text, request),
                return_exceptions=True,
            )
        else:
            # Keyword-only mode (no embedder)
            vector_result = []
            keyword_result = await self._keyword_search(query_text, request)

        if isinstance(vector_result, BaseException):
            log.exception("vector_search_failed", query=query_text[:50], exc_info=vector_result)
            vector_candidates = []
        else:
            vector_candidates = vector_result

        if isinstance(keyword_result, BaseException):
            log.warning("keyword_search_failed_in_hybrid", query=query_text[:50], error=repr(keyword_result))
            keyword_candidates = []
        else:
            keyword_candidates = keyword_result

        # Fuse results with RRF
        candidates = self._fuse_rrf(vector_candidates, keyword_candidates)

        if not candidates:
            return SearchResponse(query=request.query, results=[], total_retrieved=0, total_returned=0, latency_ms=(time.monotonic() - t0) * 1000)

        total_retrieved = len(candidates)
        top = candidates[: request.top_k]

        results = [
            SearchResult(
                chunk_id=c["chunk_id"], group_id=c["group_id"], group_name=c["group_name"],
                first_message_id=c["first_message_id"], last_message_id=c["last_message_id"],
                message_count=c["message_count"], date_from=c["date_from"], date_to=c["date_to"],
                text=c["text"], score=c["score"],
            )
            for c in top
        ]

        if request.context_hours is not None and results:
            try:
                results = await self._enrich_with_context(results, request.context_hours)
            except Exception:
                log.exception("context_enrichment_failed", query=request.query[:50])

        latency_ms = (time.monotonic() - t0) * 1000
        log.info("search_done", query=request.query[:50], retrieved=total_retrieved, returned=len(results), latency_ms=round(latency_ms, 1))
        return SearchResponse(query=request.query, results=results, total_retrieved=total_retrieved, total_returned=len(results), latency_ms=round(latency_ms, 1))

    async def _vector_search(self, query_vector: list[float], request: SearchRequest) -> list[dict]:
        vec_str = "[" + ",".join(f"{v:.8f}" for v in query_vector) + "]"

        filters = ["mc.embedding IS NOT NULL", "ic.is_deleted = FALSE"]
        params: dict = {"query_vec": vec_str, "limit": self._default_top_k_retrieval}

        if request.group_ids:
            filters.append("mc.group_id = ANY(:group_ids)")
            params["group_ids"] = request.group_ids
        # Overlap: chunk [date_from, date_to] intersects query [date_from, date_to]
        if request.date_from and request.date_to:
            filters.append("mc.date_to >= :date_from AND mc.date_from <= :date_to")
            params["date_from"] = request.date_from
            params["date_to"] = request.date_to
        elif request.date_from:
            filters.append("mc.date_to >= :date_from")
            params["date_from"] = request.date_from
        elif request.date_to:
            filters.append("mc.date_from <= :date_to")
            params["date_to"] = request.date_to

        where_clause = "WHERE " + " AND ".join(filters)

        query = text(f"""
            SELECT mc.id, mc.group_id, mc.group_name, mc.first_message_id, mc.last_message_id,
                   mc.message_count, mc.date_from, mc.date_to, mc.text,
                   1 - (mc.embedding <=> CAST(:query_vec AS vector)) AS score
            FROM message_chunks mc
            INNER JOIN ingestion_cursors ic ON ic.group_id = mc.group_id
            {where_clause}
            ORDER BY mc.embedding <=> CAST(:query_vec AS vector)
            LIMIT :limit
        """)

        async with self._engine.connect() as conn:
            result = await conn.execute(query, params)
            rows = result.fetchall()

        return [
            {"chunk_id": r[0], "group_id": r[1], "group_name": r[2],
             "first_message_id": r[3], "last_message_id": r[4],
             "message_count": r[5], "date_from": r[6], "date_to": r[7],
             "text": r[8], "score": float(r[9])}
            for r in rows
        ]

    async def _keyword_search(self, query_text: str, request: SearchRequest) -> list[dict]:
        """Full-text search using tsvector GIN index on message_chunks."""
        if not query_text.strip():
            return []

        filters = ["mc.text_vector @@ websearch_to_tsquery('simple', :query)", "ic.is_deleted = FALSE"]
        params: dict = {"query": query_text.strip(), "limit": self._default_top_k_retrieval}

        if request.group_ids:
            filters.append("mc.group_id = ANY(:group_ids)")
            params["group_ids"] = request.group_ids
        if request.date_from and request.date_to:
            filters.append("mc.date_to >= :date_from AND mc.date_from <= :date_to")
            params["date_from"] = request.date_from
            params["date_to"] = request.date_to
        elif request.date_from:
            filters.append("mc.date_to >= :date_from")
            params["date_from"] = request.date_from
        elif request.date_to:
            filters.append("mc.date_from <= :date_to")
            params["date_to"] = request.date_to

        where_clause = "WHERE " + " AND ".join(filters)

        query = text(f"""
            SELECT mc.id, mc.group_id, mc.group_name, mc.first_message_id, mc.last_message_id,
                   mc.message_count, mc.date_from, mc.date_to, mc.text,
                   ts_rank(mc.text_vector, websearch_to_tsquery('simple', :query)) AS rank
            FROM message_chunks mc
            INNER JOIN ingestion_cursors ic ON ic.group_id = mc.group_id
            {where_clause}
            ORDER BY rank DESC
            LIMIT :limit
        """)

        async with self._engine.connect() as conn:
            result = await conn.execute(query, params)
            rows = result.fetchall()

        return [
            {"chunk_id": r[0], "group_id": r[1], "group_name": r[2],
             "first_message_id": r[3], "last_message_id": r[4],
             "message_count": r[5], "date_from": r[6], "date_to": r[7],
             "text": r[8], "score": float(r[9])}
            for r in rows
        ]

    def _fuse_rrf(
        self,
        vector_candidates: list[dict],
        keyword_candidates: list[dict],
        k: int = 60,
    ) -> list[dict]:
        """Reciprocal Rank Fusion with optional recency boost.

        Merges vector and keyword ranked lists using 1/(k+rank) scoring.
        When recency_boost_scale > 0, applies an exponential time-decay
        multiplier: boost = 1 + scale * e^(-age_days/365). Recent content
        scores up to (1 + scale)x, very old content approaches 1.0x (no penalty).
        """
        vector_ranks = {c["chunk_id"]: i + 1 for i, c in enumerate(vector_candidates)}
        keyword_ranks = {c["chunk_id"]: i + 1 for i, c in enumerate(keyword_candidates)}

        # Deduplicate candidates, preferring vector version for metadata
        all_candidates: dict[int, dict] = {}
        for c in keyword_candidates:
            all_candidates[c["chunk_id"]] = c
        for c in vector_candidates:
            all_candidates[c["chunk_id"]] = c

        now = datetime.now(timezone.utc)
        scored: list[tuple[float, dict]] = []

        for chunk_id, candidate in all_candidates.items():
            rrf = 0.0
            if chunk_id in vector_ranks:
                rrf += 1.0 / (k + vector_ranks[chunk_id])
            if chunk_id in keyword_ranks:
                rrf += 1.0 / (k + keyword_ranks[chunk_id])

            if self._recency_boost_scale > 0:
                rrf *= self._recency_multiplier(candidate, now)

            scored.append((rrf, {**candidate, "score": rrf}))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [entry for _, entry in scored]

    def _recency_multiplier(self, candidate: dict, now: datetime) -> float:
        """Compute time-decay multiplier for a candidate chunk.

        Returns a value in [1.0, 1.0 + scale]: recent → higher, old → 1.0.
        """
        chunk_date = candidate.get("date_to") or candidate.get("date_from")
        if chunk_date is None:
            return 1.0
        age_days = max(0.0, (now - chunk_date).total_seconds() / 86400)
        decay = math.exp(-age_days / 365.0)
        return 1.0 + self._recency_boost_scale * decay

    async def _enrich_with_context(
        self, results: list[SearchResult], context_hours: float, max_context_per_result: int = 50,
    ) -> list[SearchResult]:
        if not results:
            return results

        delta = timedelta(hours=context_hours)

        # Batch LATERAL JOIN for all results at once
        values_parts = []
        params: dict = {"ctx_limit": max_context_per_result}
        for i, r in enumerate(results):
            values_parts.append(f"(:gid_{i}::bigint, :cid_{i}::bigint, :df_{i}::timestamptz, :dt_{i}::timestamptz)")
            params[f"gid_{i}"] = r.group_id
            params[f"cid_{i}"] = r.chunk_id
            params[f"df_{i}"] = r.date_from - delta
            params[f"dt_{i}"] = r.date_to + delta

        values_sql = ", ".join(values_parts)

        query = text(f"""
            WITH anchors(group_id, chunk_id, date_from, date_to) AS (
                VALUES {values_sql}
            )
            SELECT a.chunk_id AS anchor_cid, a.group_id AS anchor_gid,
                   m.message_id, m.date, m.author_username, m.author_name, m.text
            FROM anchors a
            INNER JOIN message_chunks mc ON mc.id = a.chunk_id AND mc.group_id = a.group_id
            JOIN LATERAL (
                SELECT tm.message_id, tm.date, tm.author_username, tm.author_name, tm.text
                FROM telegram_messages tm
                WHERE tm.group_id = a.group_id
                  AND tm.date BETWEEN a.date_from AND a.date_to
                  AND (
                    (cardinality(mc.message_ids) > 0
                     AND NOT (tm.message_id = ANY(mc.message_ids)))
                    OR (cardinality(mc.message_ids) = 0
                        AND NOT (
                            tm.message_id BETWEEN LEAST(mc.first_message_id, mc.last_message_id)
                                          AND GREATEST(mc.first_message_id, mc.last_message_id)
                        ))
                  )
                ORDER BY tm.date
                LIMIT :ctx_limit
            ) m ON true
        """)

        try:
            async with self._engine.connect() as conn:
                rows = await conn.execute(query, params)
                all_ctx = rows.fetchall()
        except Exception:
            log.warning("batch_context_query_failed", result_count=len(results), exc_info=True)
            return results

        # Group context by (anchor_gid, anchor_cid)
        ctx_map: dict[tuple[int, int], list[ContextMessage]] = {}
        for row in all_ctx:
            key = (row[1], row[0])  # (anchor_gid, anchor_cid)
            ctx_map.setdefault(key, []).append(
                ContextMessage(message_id=row[2], date=row[3], author_username=row[4], author_name=row[5], text=row[6])
            )

        for result in results:
            result.context_messages = ctx_map.get((result.group_id, result.chunk_id), [])

        return results
