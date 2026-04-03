from __future__ import annotations

import asyncio

import structlog
from apscheduler.events import EVENT_JOB_ERROR
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from src.config import Settings
from src.ingestion.embedder import OllamaEmbedder
from src.ingestion.parser import TelegramParser
from src.ingestion.preprocessor import chunk_messages, preprocess
from src.ingestion.store import MessageStore

log = structlog.get_logger(__name__)


async def _configured_group_ids(parser: TelegramParser, groups: list[str | int]) -> list[int]:
    """Resolve GROUPS env entries to numeric Telegram group ids (skip failures)."""
    ids: list[int] = []
    for g in groups:
        try:
            gid, _ = await parser.resolve_group(g)
            ids.append(gid)
        except Exception:
            log.warning("group_resolve_skipped", group=g, hint="excluded_from_config_flags")
    return ids


def _id_space_progress(highest_scanned_id: int, chat_top_message_id: int | None) -> float | None:
    """Rough 0..1 by message_id vs newest in chat (IDs without text still count in range)."""
    if chat_top_message_id is None or chat_top_message_id <= 0:
        return None
    return round(min(1.0, max(0.0, highest_scanned_id / chat_top_message_id)), 4)


async def sync_group(
    group: int | str, parser: TelegramParser,
    store: MessageStore, settings: Settings, embedder: OllamaEmbedder | None,
) -> None:
    """Sync a single group: fetch → preprocess → store messages → chunk → embed chunks."""
    try:
        group_id, group_name = await parser.resolve_group(group)
        total_inserted = 0
        total_chunks = 0
        total_embedded = 0
        batch_num = 0

        cursor_intro = await store.get_cursor(group_id)
        db_intro = await store.count_messages_for_group(group_id)
        newest_intro: int | None = None
        try:
            newest_intro = await parser.get_newest_message_id(group)
        except Exception:
            pass
        gap_intro = max(0, newest_intro - cursor_intro) if newest_intro is not None else None
        log.info(
            "sync_group_intro",
            group=group_name,
            group_id=group_id,
            progress=_id_space_progress(cursor_intro, newest_intro),
            cursor_message_id=cursor_intro,
            db_messages=db_intro,
            chat_top_message_id=newest_intro,
            ids_to_top_approx=gap_intro,
        )

        while True:
            batch_num += 1
            cursor = await store.get_cursor(group_id)
            newest_id: int | None = None
            try:
                newest_id = await parser.get_newest_message_id(group)
            except Exception:
                pass
            db_before = await store.count_messages_for_group(group_id)

            raw_messages = await parser.fetch_history(
                group,
                min_id=cursor,
                limit=settings.max_messages_per_sync,
                chat_top_message_id=newest_id,
            )

            if not raw_messages:
                log.info(
                    "sync_group_idle",
                    group=group_name,
                    batch=batch_num,
                    progress=1.0 if newest_id and cursor >= newest_id else _id_space_progress(cursor, newest_id),
                    cursor_message_id=cursor,
                    db_messages=db_before,
                    chat_top_message_id=newest_id,
                )
                break

            current_msg_ids = {m.message_id for m in raw_messages}
            reply_parent_ids = [
                m.reply_to_msg_id for m in raw_messages
                if m.reply_to_msg_id and m.reply_to_msg_id not in current_msg_ids
            ]
            parent_texts = await store.get_parent_texts(group_id, reply_parent_ids) if reply_parent_ids else {}

            processed = preprocess(raw_messages, parent_texts=parent_texts)
            if not processed:
                log.info(
                    "sync_group_preprocess_empty",
                    group=group_name,
                    batch=batch_num,
                    progress=_id_space_progress(cursor, newest_id),
                    raw_with_text=len(raw_messages),
                )
                break

            hashes = [m.content_hash for m in processed]
            new_hashes = await store.filter_new_hashes(group_id, hashes)
            new_processed = [m for m in processed if m.content_hash in new_hashes]
            max_id = max(m.message_id for m in processed)
            duplicate_count = len(processed) - len(new_processed)

            if not new_processed:
                await store.update_cursor(group_id, group_name, max_id, 0)
                log.info(
                    "sync_group_duplicates_only",
                    group=group_name,
                    batch=batch_num,
                    progress=_id_space_progress(max_id, newest_id),
                    preprocessed=len(processed),
                    duplicates=duplicate_count,
                    cursor_advanced_to=max_id,
                )
                break

            # Store raw messages
            inserted = await store.upsert_messages(new_processed)
            await store.update_cursor(group_id, group_name, max_id, inserted)
            total_inserted += inserted

            # Chunk and embed
            chunks = chunk_messages(new_processed, max_tokens=settings.chunk_max_tokens)
            chunks_inserted_batch = 0
            embedded_batch = 0
            if chunks:
                chunk_hashes = [c.content_hash for c in chunks]
                new_chunk_hashes = await store.filter_new_chunk_hashes(group_id, chunk_hashes)
                new_chunks = [c for c in chunks if c.content_hash in new_chunk_hashes]

                if new_chunks:
                    chunks_inserted_batch = await store.upsert_chunks(new_chunks)
                    total_chunks += chunks_inserted_batch

                    # Embed new chunks (non-fatal, skipped if embeddings disabled)
                    if embedder is not None:
                        try:
                            chunk_texts = [c.text for c in new_chunks]
                            vectors = await embedder.embed_texts(chunk_texts)

                            # Get chunk IDs from DB (just inserted)
                            async with store._engine.connect() as conn:
                                from sqlalchemy import text as sa_text
                                result = await conn.execute(
                                    sa_text("SELECT id, content_hash FROM message_chunks WHERE group_id = :gid AND content_hash = ANY(:hashes)"),
                                    {"gid": group_id, "hashes": [c.content_hash for c in new_chunks]},
                                )
                                hash_to_id = {r[1]: r[0] for r in result.fetchall()}

                            embed_rows = [
                                {"chunk_id": hash_to_id[c.content_hash], "embedding": vec, "embedding_model": settings.embedding_model}
                                for c, vec in zip(new_chunks, vectors)
                                if c.content_hash in hash_to_id
                            ]
                            embedded_batch = await store.upsert_chunk_embeddings(embed_rows)
                            total_embedded += embedded_batch
                        except Exception:
                            log.warning("embedding_failed_batch", group=group_name, batch=batch_num, exc_info=True)

            db_after = await store.count_messages_for_group(group_id)
            approx_ids_past_batch = max(0, newest_id - max_id) if newest_id is not None else None
            more_batches_likely = (
                len(raw_messages) >= settings.max_messages_per_sync
                or (newest_id is not None and max_id < newest_id)
            )
            log.info(
                "sync_batch",
                group=group_name,
                batch=batch_num,
                progress=_id_space_progress(max_id, newest_id),
                inserted=inserted,
                run_total_inserted=total_inserted,
                db_messages=db_after,
                ids_left_approx=approx_ids_past_batch,
                chunks_new=chunks_inserted_batch,
                more_batches=more_batches_likely,
            )

        newest_fin: int | None = None
        try:
            newest_fin = await parser.get_newest_message_id(group)
        except Exception:
            pass
        cursor_fin = await store.get_cursor(group_id)
        db_fin = await store.count_messages_for_group(group_id)
        gap_fin = max(0, newest_fin - cursor_fin) if newest_fin is not None else None
        log.info(
            "sync_group_finished",
            group=group_name,
            batches_run=batch_num,
            progress=_id_space_progress(cursor_fin, newest_fin),
            inserted_run=total_inserted,
            chunks_new=total_chunks,
            embeddings_chunks=total_embedded,
            db_messages=db_fin,
            cursor_message_id=cursor_fin,
            chat_top_message_id=newest_fin,
            ids_to_top_approx=gap_fin,
        )

    except Exception:
        log.exception("sync_group_error", group=group)
        raise


async def embed_orphan_chunks(
    store: MessageStore, embedder: OllamaEmbedder | None, settings: Settings,
    max_batches: int = 10,
) -> int:
    """Embed chunks that have no embedding (orphans from failed runs). Non-fatal."""
    if embedder is None:
        return 0
    total_embedded = 0
    for _ in range(max_batches):
        batch = await store.get_chunks_without_embeddings(limit=settings.embedding_batch_size)
        if not batch:
            break
        try:
            texts = [c["text"] for c in batch]
            vectors = await embedder.embed_texts(texts)
            embed_rows = [
                {"chunk_id": c["chunk_id"], "embedding": vec, "embedding_model": settings.embedding_model}
                for c, vec in zip(batch, vectors)
            ]
            embedded = await store.upsert_chunk_embeddings(embed_rows)
            total_embedded += embedded
        except Exception:
            log.warning("embed_orphans_batch_failed", batch_size=len(batch), exc_info=True)
            break
    if total_embedded > 0:
        log.info("embed_orphans_done", embedded=total_embedded)
    return total_embedded


async def sync_all_groups(
    parser: TelegramParser, store: MessageStore, settings: Settings, embedder: OllamaEmbedder | None,
) -> None:
    """Sync all groups in parallel."""
    db_before = await store.get_stats()
    ch_before = await store.get_chunk_embedding_stats()
    log.info(
        "sync_all_start",
        group_count=len(settings.groups_list),
        db_messages=db_before["total_messages"],
        chunks_embedded=ch_before["embedded"],
        chunks_total=ch_before["total"],
        chunk_coverage_pct=ch_before["coverage_pct"],
    )

    configured_ids = list(dict.fromkeys(await _configured_group_ids(parser, settings.groups_list)))
    await store.apply_group_config_flags(configured_ids)

    async def safe_sync(group):
        try:
            await sync_group(group, parser, store, settings, embedder)
            return None
        except Exception:
            log.exception("sync_all_group_failed", group=group)
            return group

    results = await asyncio.gather(*[safe_sync(g) for g in settings.groups_list])
    errors = [r for r in results if r is not None]

    if errors:
        log.error("sync_all_completed_with_errors", total_groups=len(settings.groups_list), failed=len(errors))
    db_after = await store.get_stats()
    ch_after = await store.get_chunk_embedding_stats()
    log.info(
        "sync_all_done",
        db_messages=db_after["total_messages"],
        chunks_embedded=ch_after["embedded"],
        chunks_total=ch_after["total"],
        chunk_coverage_pct=ch_after["coverage_pct"],
        failed_groups=errors or None,
    )

    # Embed orphan chunks from previous failed runs
    try:
        await embed_orphan_chunks(store, embedder, settings)
    except Exception:
        log.warning("embed_orphans_failed", exc_info=True)


def _on_job_error(event):
    log.error(
        "scheduler_job_error",
        job_id=event.job_id,
        exception=repr(event.exception),
        traceback=event.traceback,
    )


def build_scheduler(
    parser: TelegramParser, store: MessageStore, settings: Settings, embedder: OllamaEmbedder | None,
) -> AsyncIOScheduler:
    scheduler = AsyncIOScheduler()
    scheduler.add_job(
        sync_all_groups, trigger="interval", minutes=settings.sync_interval_minutes,
        args=[parser, store, settings, embedder],
        id="sync_all_groups", replace_existing=True, max_instances=1,
    )
    scheduler.add_listener(_on_job_error, EVENT_JOB_ERROR)
    return scheduler
