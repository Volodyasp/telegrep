# TelegramGroupParser

Semantic search over Telegram group messages via MCP (Model Context Protocol). Ingests messages from configured Telegram groups, chunks and embeds them with Ollama, stores in pgvector, and exposes hybrid search (vector + keyword with RRF fusion) through an MCP server for AI assistants or direct HTTP API.

## Architecture

```
Telegram Groups --> Telethon parser --> preprocess (HTML clean, thread chains, dedup)
    --> chunk (~512 tokens) --> Ollama embed (qwen3-embedding:0.6b, 1024-dim)
    --> pgvector HNSW index --> APScheduler (15-min sync)

Query --> hybrid search (vector cosine + keyword tsvector, RRF fusion + recency boost)
    --> optional context enrichment (+/-N hours) --> JSON response
```

**Stack:** Python 3.12+, FastAPI, Telethon, Ollama, PostgreSQL + pgvector, MCP SDK

## Quick Start

```bash
# 1. Configure
cp .env.example .env
# Fill in: TELEGRAM_API_ID, TELEGRAM_API_HASH, TELEGRAM_PHONE, GROUPS

# 2. Authenticate Telegram (once)
cd telegram_parser && uv run python -m src.ingestion.auth && cd ..

# 3. Start
docker compose up -d

# 4. (Optional) Connect an MCP client
# StreamableHTTP endpoint: http://localhost:8000/mcp/mcp
# SSE endpoint: http://localhost:8000/mcp/sse
```

### macOS one-command start

```bash
./run.sh
```

Handles everything automatically: installs/starts Ollama, pulls the embedding model, starts Postgres, runs migrations, authenticates Telegram (first time), backfills if DB is empty, and starts the API. Reads `ENABLE_EMBEDDINGS` from `.env`.

### Keyword-only mode (no Ollama needed)

Set `ENABLE_EMBEDDINGS=false` in `.env` to run without an embedding model. Only keyword search (`keyword_search` MCP tool) will be available; semantic search is disabled. Useful for quick setup or low-resource environments.

## MCP Tools

| Tool | Purpose |
|------|---------|
| `search_telegram` | Semantic similarity search with optional date filtering and context enrichment |
| `keyword_search` | Full-text search with PostgreSQL websearch syntax ("exact phrase", OR, -exclude) |
| `list_groups` | List monitored groups with metadata, message counts, sync status |
| `get_group_activity` | Group analytics: top authors, monthly volume, embedding coverage |
| `get_message_context` | Surrounding messages for a chunk (configurable time window) |

## Services

| Service | Port | Notes |
|---------|------|-------|
| PostgreSQL (pgvector) | 5433 | Mapped from internal 5432 to avoid conflicts |
| FastAPI + MCP | 8000 | `/health`, `/search`, `/mcp` (StreamableHTTP) |
| Ollama | 11434 | Runs natively on host, Docker uses `host.docker.internal` |

## Development

All commands from `telegram_parser/`:

```bash
uv run pytest tests/unit -v                    # Unit tests (fast, no deps)
uv run pytest tests/unit/test_searcher.py -v   # Single file
uv run pytest tests/unit/test_searcher.py::test_fuse_rrf_recency_boosts_newer -v  # Single test

# E2E (requires postgres on 5433)
docker compose -f ../docker-compose.yml up -d postgres
DATABASE_URL="postgresql+asyncpg://tgparser:changeme@localhost:5433/tgparser" uv run pytest tests/e2e -v

# Rebuild after code changes
docker compose up --build -d
```

## Key Design Decisions

- **Ollama-only embeddings** -- no external API costs, runs locally on Apple Silicon
- **Hybrid search with RRF** -- vector search catches meaning, keyword search catches exact terms, Reciprocal Rank Fusion merges both
- **Recency boost** -- exponential time-decay multiplier in RRF scoring favors fresh content (configurable via `RECENCY_BOOST_SCALE`)
- **Orphan embedding recovery** -- scheduler auto-embeds chunks that failed in prior runs, ensuring eventual 100% coverage
- **Thread chains** -- reply messages concatenated with parent context (`[Context]/[Reply]`) before chunking for better semantic understanding
- **Chunk-level dedup** -- SHA256 content hashes prevent duplicate chunks across re-ingestion
