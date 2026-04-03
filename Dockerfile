FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

WORKDIR /app

COPY telegram_parser/pyproject.toml telegram_parser/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY telegram_parser/src/ src/
COPY telegram_parser/migrations/ migrations/

EXPOSE 8000

CMD ["uv", "run", "python", "-m", "src.main"]
