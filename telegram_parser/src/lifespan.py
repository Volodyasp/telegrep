from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from telethon import TelegramClient

from src.config import get_settings
from src.db import build_engine
from src.ingestion.embedder import OllamaEmbedder
from src.ingestion.parser import TelegramParser
from src.ingestion.scheduler import build_scheduler, sync_all_groups
from src.ingestion.store import MessageStore
from src.logging import configure_logging
from src.mcp.tools import set_engine, set_searcher
from src.migrate import run_migrations
from src.retrieval.searcher import Searcher

log = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging("tgparser", settings.log_level)

    run_migrations(settings.database_url)

    engine = build_engine(settings.database_url)

    # Embedder (optional — disabled via ENABLE_EMBEDDINGS=false)
    embedder = None
    if settings.enable_embeddings:
        embedder = OllamaEmbedder(
            ollama_url=settings.ollama_url,
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            batch_size=settings.embedding_batch_size,
        )
        log.info("embedder_configured", url=settings.ollama_url, model=settings.embedding_model, dim=settings.embedding_dimensions)
    else:
        log.info("embeddings_disabled", hint="keyword search only")

    # Retrieval
    searcher = Searcher(engine=engine, embedder=embedder, top_k_retrieval=settings.top_k_retrieval, recency_boost_scale=settings.recency_boost_scale)

    app.state.searcher = searcher
    app.state.embedder = embedder
    app.state.engine = engine
    app.state.settings = settings
    set_searcher(searcher)
    set_engine(engine)

    # Ingestion
    session_path = settings.telethon_session_path.removesuffix(".session")
    client = TelegramClient(session_path, settings.telegram_api_id, settings.telegram_api_hash)
    parser = TelegramParser(client)
    store = MessageStore(engine)
    app.state.store = store

    try:
        await parser.connect()
    except Exception as e:
        raise RuntimeError(
            f"Failed to connect Telegram client: {e}. "
            f"Run 'uv run python -m src.ingestion.auth' to create/refresh session."
        ) from e

    if not settings.groups_list:
        log.warning("no_groups_configured", hint="Set GROUPS in .env (comma-separated group IDs or usernames)")

    log.info("initial_sync_start")
    try:
        await sync_all_groups(parser, store, settings, embedder)
    except Exception:
        log.exception("initial_sync_failed", hint="Service starting without initial sync; scheduler will retry")

    scheduler = build_scheduler(parser, store, settings, embedder)
    scheduler.start()
    log.info("scheduler_started", interval_minutes=settings.sync_interval_minutes)

    # Start MCP StreamableHTTP session manager
    from src.mcp.tools import mcp as mcp_server
    async with mcp_server.session_manager.run():
        yield

    try:
        scheduler.shutdown(wait=False)
    except Exception:
        log.exception("shutdown_error", component="scheduler")
    try:
        await parser.disconnect()
    except Exception:
        log.exception("shutdown_error", component="parser")
    if embedder is not None:
        try:
            await embedder.close()
        except Exception:
            log.exception("shutdown_error", component="embedder")
    try:
        await engine.dispose()
    except Exception:
        log.exception("shutdown_error", component="engine")
