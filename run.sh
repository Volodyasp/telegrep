#!/bin/bash
set -e

echo "══════════════════════════════════════"
echo "  TelegramGroupParser — Start"
echo "══════════════════════════════════════"

# 1. Check Ollama (skip if ENABLE_EMBEDDINGS=false)
ENABLE_EMBEDDINGS=$(grep -E '^ENABLE_EMBEDDINGS=' .env 2>/dev/null | cut -d= -f2 | tr '[:upper:]' '[:lower:]')
if [ "$ENABLE_EMBEDDINGS" != "false" ]; then
    if ! command -v ollama &>/dev/null; then
        echo "Installing Ollama..."
        brew install ollama
    fi

    if ! brew services list | grep ollama | grep -q started; then
        echo "Starting Ollama service..."
        brew services start ollama
        sleep 3
    fi

    MODEL="qwen3-embedding:0.6b"
    if ! ollama list 2>/dev/null | grep -q "$MODEL"; then
        echo "Pulling $MODEL..."
        ollama pull "$MODEL"
    fi
    echo "✓ Ollama ready ($MODEL)"
else
    echo "⊘ Embeddings disabled (keyword search only)"
fi

# 2. Check Docker
if ! docker info &>/dev/null; then
    echo "✗ Docker is not running. Start Docker Desktop first."
    exit 1
fi

# 3. Start Postgres
docker compose up -d postgres
echo "Waiting for Postgres..."
until docker compose exec -T postgres pg_isready -U tgparser &>/dev/null; do
    sleep 1
done
echo "✓ Postgres ready"

# 3.5 Run schema migrations
cd telegram_parser && uv run python -c "
from src.migrate import run_migrations
import os
url = os.environ.get('DATABASE_URL', 'postgresql+asyncpg://tgparser:changeme@localhost:5433/tgparser')
run_migrations(url)
" && cd ..
echo "✓ Migrations applied"

# 4. Check if Telegram session exists
if [ ! -f telegram_parser/sessions/tgparser.session ]; then
    echo ""
    echo "── Telegram auth needed (first time only) ──"
    cd telegram_parser && uv run python -m src.ingestion.auth && cd ..
fi

# 5. Backfill if DB is empty
MSG_COUNT=$(docker compose exec -T postgres psql -U tgparser -d tgparser -tAc \
    "SELECT COUNT(*) FROM telegram_messages" 2>/dev/null || echo "0")

if [ "$MSG_COUNT" = "0" ] || [ -z "$MSG_COUNT" ]; then
    echo ""
    echo "── Initial backfill ──"
    cd telegram_parser && uv run python -m src.ingestion.backfill && cd ..
fi

echo "✓ Database: $MSG_COUNT messages"

# 6. Start API
docker compose up -d api
echo ""
echo "══════════════════════════════════════"
echo "  ✓ Running!"
echo "  API:    http://localhost:8000"
echo "  Health: http://localhost:8000/health"
echo "  MCP:    http://localhost:8000/mcp/sse"
echo "══════════════════════════════════════"
