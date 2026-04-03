"""
Native backfill: sync messages, chunk, embed.

    cd telegram_parser
    uv run python -m src.ingestion.backfill

Requires: docker compose up -d postgres, ollama running natively
"""
import asyncio
import os
import re

from dotenv import load_dotenv

for env_path in [".env", "../.env"]:
    if os.path.exists(env_path):
        load_dotenv(env_path)
        break

if not os.environ.get("DATABASE_URL"):
    os.environ["DATABASE_URL"] = "postgresql+asyncpg://tgparser:changeme@localhost:5433/tgparser"

import structlog
from tqdm import tqdm

from src.config import get_settings
from src.db import build_engine
from src.ingestion.embedder import OllamaEmbedder
from src.ingestion.parser import TelegramParser
from src.ingestion.preprocessor import chunk_messages, preprocess
from src.ingestion.store import MessageStore
from src.logging import configure_logging

from telethon import TelegramClient

log = structlog.get_logger(__name__)

# tqdm mis-counts terminal width for emoji / CJK; keep bar labels mostly ASCII.
_EMOJI_RUN = re.compile(
    "[\U0001F300-\U0001FAFF\U00002700-\U000027BF\U0000FE00-\U0000FE0F\U0000200D]+"
)


def _ascii_bar_label(name: str, max_len: int = 44) -> str:
    s = _EMOJI_RUN.sub("", name)
    s = " ".join(s.split())
    if len(s) > max_len:
        s = s[: max_len - 1] + "..."
    return s or "(group)"


async def backfill_group(group, parser, store, settings, group_bar):
    group_id, group_name = await parser.resolve_group(group)
    short = _ascii_bar_label(group_name)
    group_bar.set_postfix_str(short)

    cursor0 = await store.get_cursor(group_id)
    newest_id = None
    try:
        newest_id = await parser.get_newest_message_id(group)
    except Exception:
        pass
    # ID gap ~= upper bound on messages left (includes non-text); tqdm total is approximate.
    est_total = None
    if newest_id is not None and newest_id > cursor0:
        est_total = newest_id - cursor0

    if est_total is not None:
        msg_fmt = "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} msg [{elapsed}<{remaining}, {rate_fmt}]"
    else:
        msg_fmt = "{desc}: {n_fmt} msg new [{elapsed}, {rate_fmt}]"

    msg_bar = tqdm(
        total=est_total,
        desc="  msgs",
        unit="",
        position=1,
        leave=False,
        ascii=True,
        mininterval=0.25,
        bar_format=msg_fmt,
        file=getattr(group_bar, "file", None),
    )
    total_inserted = 0

    while True:
        cursor = await store.get_cursor(group_id)
        newest_loop: int | None = None
        try:
            newest_loop = await parser.get_newest_message_id(group)
        except Exception:
            pass
        raw_messages = await parser.fetch_history(
            group,
            min_id=cursor,
            limit=settings.max_messages_per_sync,
            chat_top_message_id=newest_loop,
        )
        if not raw_messages:
            break

        current_msg_ids = {m.message_id for m in raw_messages}
        reply_parent_ids = [m.reply_to_msg_id for m in raw_messages if m.reply_to_msg_id and m.reply_to_msg_id not in current_msg_ids]
        parent_texts = await store.get_parent_texts(group_id, reply_parent_ids) if reply_parent_ids else {}

        processed = preprocess(raw_messages, parent_texts=parent_texts)
        if not processed:
            break

        hashes = [m.content_hash for m in processed]
        new_hashes = await store.filter_new_hashes(group_id, hashes)
        new_processed = [m for m in processed if m.content_hash in new_hashes]
        max_id = max(m.message_id for m in processed)

        if not new_processed:
            await store.update_cursor(group_id, group_name, max_id, 0)
            break

        inserted = await store.upsert_messages(new_processed)
        await store.update_cursor(group_id, group_name, max_id, inserted)
        total_inserted += inserted
        msg_bar.update(len(new_processed))
        group_bar.set_postfix_str(f"{short} | +{total_inserted} new", refresh=False)
        if est_total is not None and msg_bar.total is not None and msg_bar.n > msg_bar.total:
            msg_bar.total = msg_bar.n
            msg_bar.refresh()

    msg_bar.close()
    group_bar.set_postfix_str(short, refresh=False)
    group_bar.update(1)
    tqdm.write(f"  OK {group_name}: {total_inserted} messages inserted")


async def backfill_chunks(store, settings):
    """Chunk all messages per group."""
    stats = await store.get_stats()
    groups = stats.get("groups_tracked", 0)
    print(f"  Chunking messages from {groups} group(s)...")

    # Get all group_ids
    async with store._engine.connect() as conn:
        from sqlalchemy import text
        r = await conn.execute(text("SELECT DISTINCT group_id FROM telegram_messages ORDER BY group_id"))
        group_ids = [row[0] for row in r.fetchall()]

    total_chunks = 0
    for gid in group_ids:
        offset = 0
        all_messages = []
        while True:
            batch = await store.get_messages_for_chunking(gid, limit=10000, offset=offset)
            if not batch:
                break
            all_messages.extend(batch)
            offset += len(batch)

        chunks = chunk_messages(all_messages, max_tokens=settings.chunk_max_tokens)
        if chunks:
            chunk_hashes = [c.content_hash for c in chunks]
            new_hashes = await store.filter_new_chunk_hashes(gid, chunk_hashes)
            new_chunks = [c for c in chunks if c.content_hash in new_hashes]
            if new_chunks:
                inserted = await store.upsert_chunks(new_chunks)
                total_chunks += inserted

    print(f"  ✓ {total_chunks} new chunks created")


async def backfill_embeddings(store, embedder, settings):
    """Embed all chunks without embeddings."""
    stats = await store.get_chunk_embedding_stats()
    remaining = stats["total"] - stats["embedded"]

    if remaining == 0:
        print("  All chunks already embedded.")
        return

    embed_bar = tqdm(
        total=remaining,
        desc="  embed",
        unit="chunk",
        ascii=True,
        mininterval=0.25,
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
    )

    while True:
        batch = await store.get_chunks_without_embeddings(limit=settings.embedding_batch_size)
        if not batch:
            break

        texts = [c["text"] for c in batch]
        vectors = await embedder.embed_texts(texts)

        embed_rows = [
            {"chunk_id": c["chunk_id"], "embedding": vec, "embedding_model": settings.embedding_model}
            for c, vec in zip(batch, vectors)
        ]
        await store.upsert_chunk_embeddings(embed_rows)
        embed_bar.update(len(batch))

    embed_bar.close()


async def main():
    settings = get_settings()
    configure_logging("backfill", "WARNING")

    engine = build_engine(settings.database_url)
    session_path = settings.telethon_session_path.removesuffix(".session")
    client = TelegramClient(session_path, settings.telegram_api_id, settings.telegram_api_hash)
    parser = TelegramParser(client)
    store = MessageStore(engine)
    embedder = OllamaEmbedder(
        ollama_url=settings.ollama_url, model=settings.embedding_model,
        dimensions=settings.embedding_dimensions, batch_size=settings.embedding_batch_size,
    )

    try:
        try:
            await parser.connect()
        except Exception as e:
            raise RuntimeError(f"Telegram: {e}. Run 'uv run python -m src.ingestion.auth'") from e
        print("OK Telegram connected")

        if settings.enable_embeddings:
            if not await embedder.health_check():
                raise RuntimeError(f"Ollama not reachable at {settings.ollama_url}. Run: brew install ollama && ollama pull {settings.embedding_model}")
            print(f"OK Ollama ({settings.embedding_model})")
        else:
            print("⊘ Embeddings disabled (keyword search only)")

        groups = settings.groups_list
        print(f"\n── Pass 1: Sync messages ({len(groups)} groups) ──\n")

        group_bar = tqdm(
            total=len(groups),
            desc="Pass1",
            unit="grp",
            position=0,
            ascii=True,
            mininterval=0.25,
            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} {postfix}",
        )
        failed = 0
        for group in groups:
            try:
                await backfill_group(group, parser, store, settings, group_bar)
            except Exception:
                failed += 1
                tqdm.write(f"  FAIL {group}")
                group_bar.update(1)
        group_bar.close()

        print(f"\n── Pass 2: Chunk messages ──\n")
        await backfill_chunks(store, settings)

        if settings.enable_embeddings:
            print(f"\n── Pass 3: Embed chunks ──\n")
            await backfill_embeddings(store, embedder, settings)
        else:
            print(f"\n── Pass 3: Skipped (embeddings disabled) ──\n")

        if failed == len(groups):
            print("\nFAIL: all groups failed.")
        elif failed:
            print(f"\nWARN: finished with {failed} failure(s).")
        else:
            print("\nOK Backfill complete. Run: docker compose up -d api")
    finally:
        await parser.disconnect()
        await embedder.close()
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
