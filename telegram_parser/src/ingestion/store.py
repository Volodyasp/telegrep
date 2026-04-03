from datetime import datetime, timezone

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from src.ingestion.preprocessor import MessageChunk, ProcessedMessage

log = structlog.get_logger(__name__)


class MessageStore:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    # ── Raw messages (telegram_messages) ──

    async def get_cursor(self, group_id: int) -> int:
        async with self._engine.connect() as conn:
            result = await conn.execute(
                text("SELECT last_message_id FROM ingestion_cursors WHERE group_id = :gid"),
                {"gid": group_id},
            )
            row = result.fetchone()
            return row[0] if row else 0

    async def count_messages_for_group(self, group_id: int) -> int:
        async with self._engine.connect() as conn:
            r = await conn.execute(
                text("SELECT COUNT(*) FROM telegram_messages WHERE group_id = :gid"),
                {"gid": group_id},
            )
            return int(r.scalar() or 0)

    async def upsert_messages(self, messages: list[ProcessedMessage]) -> int:
        if not messages:
            return 0

        rows = [
            {
                "group_id": m.group_id, "group_name": m.group_name,
                "message_id": m.message_id, "date": m.date,
                "author_id": m.author_id, "author_username": m.author_username,
                "author_name": m.author_name, "text": m.text,
                "reply_to_msg_id": m.reply_to_msg_id, "views": m.views,
                "forwards": m.forwards, "content_hash": m.content_hash,
                "chunk_type": m.chunk_type,
            }
            for m in messages
        ]

        stmt = text("""
            INSERT INTO telegram_messages
                (group_id, group_name, message_id, date, author_id,
                 author_username, author_name, text, reply_to_msg_id,
                 views, forwards, content_hash, chunk_type)
            VALUES
                (:group_id, :group_name, :message_id, :date, :author_id,
                 :author_username, :author_name, :text, :reply_to_msg_id,
                 :views, :forwards, :content_hash, :chunk_type)
            ON CONFLICT (group_id, message_id) DO NOTHING
            RETURNING id
        """)

        inserted = 0
        async with self._engine.begin() as conn:
            for row in rows:
                result = await conn.execute(stmt, row)
                if result.fetchone():
                    inserted += 1

        log.debug("messages_upserted", inserted=inserted, total=len(messages))
        return inserted

    async def filter_new_hashes(self, group_id: int, hashes: list[str]) -> set[str]:
        """Return hashes NOT already in telegram_messages for this group."""
        if not hashes:
            return set()
        async with self._engine.connect() as conn:
            result = await conn.execute(
                text(
                    "SELECT content_hash FROM telegram_messages "
                    "WHERE group_id = :gid AND content_hash = ANY(:hashes)"
                ),
                {"gid": group_id, "hashes": hashes},
            )
            existing = {row[0] for row in result.fetchall()}
        return set(hashes) - existing

    async def get_parent_texts(self, group_id: int, message_ids: list[int]) -> dict[int, str]:
        if not message_ids:
            return {}
        async with self._engine.connect() as conn:
            result = await conn.execute(
                text(
                    "SELECT message_id, text FROM telegram_messages "
                    "WHERE group_id = :gid AND message_id = ANY(:mids)"
                ),
                {"gid": group_id, "mids": message_ids},
            )
            return {row[0]: row[1] for row in result.fetchall()}

    async def update_cursor(self, group_id: int, group_name: str, last_message_id: int, total_delta: int) -> None:
        async with self._engine.begin() as conn:
            await conn.execute(
                text("""
                    INSERT INTO ingestion_cursors (group_id, group_name, last_message_id, last_synced_at, total_messages, is_deleted)
                    VALUES (:gid, :gname, :last_id, :now, :delta, FALSE)
                    ON CONFLICT (group_id) DO UPDATE SET
                        group_name = EXCLUDED.group_name,
                        last_message_id = GREATEST(ingestion_cursors.last_message_id, EXCLUDED.last_message_id),
                        last_synced_at = EXCLUDED.last_synced_at,
                        total_messages = ingestion_cursors.total_messages + EXCLUDED.total_messages,
                        is_deleted = FALSE
                """),
                {"gid": group_id, "gname": group_name, "last_id": last_message_id,
                 "now": datetime.now(timezone.utc), "delta": total_delta},
            )

    async def apply_group_config_flags(self, allowed_group_ids: list[int]) -> None:
        """Set is_deleted from current GROUPS: False if group_id is configured, True otherwise."""
        async with self._engine.begin() as conn:
            if not allowed_group_ids:
                await conn.execute(text("UPDATE ingestion_cursors SET is_deleted = TRUE"))
                return
            await conn.execute(
                text(
                    "UPDATE ingestion_cursors SET is_deleted = NOT (group_id = ANY(CAST(:allowed AS BIGINT[])))"
                ),
                {"allowed": allowed_group_ids},
            )

    # ── Chunks (message_chunks) ──

    async def upsert_chunks(self, chunks: list[MessageChunk]) -> int:
        if not chunks:
            return 0
        stmt = text("""
            INSERT INTO message_chunks
                (group_id, group_name, first_message_id, last_message_id, message_ids, message_count,
                 date_from, date_to, text, content_hash, token_count)
            VALUES
                (:group_id, :group_name, :first_message_id, :last_message_id, :message_ids, :message_count,
                 :date_from, :date_to, :text, :content_hash, :token_count)
            ON CONFLICT (group_id, content_hash) DO NOTHING
            RETURNING id
        """)
        inserted = 0
        async with self._engine.begin() as conn:
            for c in chunks:
                result = await conn.execute(stmt, {
                    "group_id": c.group_id, "group_name": c.group_name,
                    "first_message_id": c.first_message_id, "last_message_id": c.last_message_id,
                    "message_ids": c.message_ids,
                    "message_count": c.message_count, "date_from": c.date_from, "date_to": c.date_to,
                    "text": c.text, "content_hash": c.content_hash, "token_count": c.token_count,
                })
                if result.fetchone():
                    inserted += 1
        log.debug("chunks_upserted", inserted=inserted, total=len(chunks))
        return inserted

    async def filter_new_chunk_hashes(self, group_id: int, hashes: list[str]) -> set[str]:
        if not hashes:
            return set()
        async with self._engine.connect() as conn:
            result = await conn.execute(
                text(
                    "SELECT content_hash FROM message_chunks "
                    "WHERE group_id = :gid AND content_hash = ANY(:hashes)"
                ),
                {"gid": group_id, "hashes": hashes},
            )
            existing = {row[0] for row in result.fetchall()}
        return set(hashes) - existing

    async def upsert_chunk_embeddings(self, rows: list[dict]) -> int:
        """Update embeddings on chunks. rows: [{chunk_id, embedding, embedding_model}]"""
        if not rows:
            return 0
        stmt = text("""
            UPDATE message_chunks SET embedding = CAST(:vec AS vector), embedding_model = :model
            WHERE id = :chunk_id
        """)
        updated = 0
        async with self._engine.begin() as conn:
            for row in rows:
                vec_str = "[" + ",".join(f"{v:.8f}" for v in row["embedding"]) + "]"
                result = await conn.execute(stmt, {
                    "vec": vec_str, "model": row["embedding_model"], "chunk_id": row["chunk_id"],
                })
                updated += result.rowcount
        return updated

    async def get_chunks_without_embeddings(self, limit: int = 1000) -> list[dict]:
        async with self._engine.connect() as conn:
            result = await conn.execute(
                text("""
                    SELECT mc.id, mc.text FROM message_chunks mc
                    INNER JOIN ingestion_cursors ic ON ic.group_id = mc.group_id AND ic.is_deleted = FALSE
                    WHERE mc.embedding IS NULL
                    ORDER BY mc.id
                    LIMIT :limit
                """),
                {"limit": limit},
            )
            return [{"chunk_id": r[0], "text": r[1]} for r in result.fetchall()]

    async def get_chunk_embedding_stats(self) -> dict:
        async with self._engine.connect() as conn:
            r = await conn.execute(text("SELECT COUNT(*) AS total, COUNT(embedding) AS embedded FROM message_chunks"))
            row = r.fetchone()
            total, embedded = row[0], row[1]
            return {"total": total, "embedded": embedded, "coverage_pct": round(embedded / total * 100, 1) if total > 0 else 0}

    async def get_messages_for_chunking(self, group_id: int, limit: int = 10000, offset: int = 0) -> list[ProcessedMessage]:
        """Load messages from DB for chunking (backfill use)."""
        async with self._engine.connect() as conn:
            result = await conn.execute(
                text("""
                    SELECT group_id, group_name, message_id, date, author_id, author_username, author_name,
                           text, reply_to_msg_id, views, forwards, content_hash, chunk_type
                    FROM telegram_messages WHERE group_id = :gid ORDER BY date LIMIT :limit OFFSET :offset
                """),
                {"gid": group_id, "limit": limit, "offset": offset},
            )
            return [
                ProcessedMessage(
                    group_id=r[0], group_name=r[1], message_id=r[2], date=r[3],
                    author_id=r[4], author_username=r[5], author_name=r[6], text=r[7],
                    reply_to_msg_id=r[8], views=r[9], forwards=r[10],
                    content_hash=r[11], chunk_type=r[12],
                )
                for r in result.fetchall()
            ]

    # ── Stats ──

    async def get_stats(self) -> dict:
        async with self._engine.connect() as conn:
            r1 = await conn.execute(text("SELECT COUNT(*) FROM telegram_messages"))
            r2 = await conn.execute(text("SELECT COUNT(*) FROM ingestion_cursors"))
            r3 = await conn.execute(text("SELECT MAX(last_synced_at) FROM ingestion_cursors"))
            return {"total_messages": r1.scalar(), "groups_tracked": r2.scalar(), "last_sync_at": r3.scalar()}
