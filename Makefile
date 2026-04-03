.PHONY: setup start stop backfill test logs health search

# First-time setup: install Ollama + pull model + Telegram auth
setup:
	@echo "── Installing Ollama ──"
	brew install ollama || true
	brew services start ollama
	@sleep 2
	ollama pull qwen3-embedding:0.6b
	@echo "── Telegram auth ──"
	cd telegram_parser && uv run python -m src.ingestion.auth

# Start everything (postgres + api). Ollama must be running natively.
start:
	docker compose up -d
	@echo "✓ API: http://localhost:8000  Health: http://localhost:8000/health"

# Stop everything
stop:
	docker compose stop

# Reset DB and backfill from scratch (native, fast)
backfill:
	docker compose down -v
	docker compose up -d postgres
	@sleep 3
	cd telegram_parser && uv run python -c "from src.migrate import run_migrations; run_migrations('postgresql+asyncpg://tgparser:changeme@localhost:5433/tgparser')"
	cd telegram_parser && uv run python -m src.ingestion.backfill
	@echo "\n── Starting API ──"
	docker compose up -d api

# Run tests
test:
	cd telegram_parser && uv run pytest tests/unit -v

# View API logs
logs:
	docker compose logs -f api

# Health check
health:
	@curl -s http://localhost:8000/health | python3 -m json.tool

# Quick search test
search:
	@curl -s -X POST http://localhost:8000/search \
		-H "Content-Type: application/json" \
		-d '{"query": "citizenship", "top_k": 3}' | python3 -m json.tool
