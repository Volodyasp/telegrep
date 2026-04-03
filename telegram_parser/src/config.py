from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Database
    database_url: str

    # Ollama
    ollama_url: str = "http://localhost:11434"
    embedding_model: str = "qwen3-embedding:0.6b"
    embedding_dimensions: int = 1024
    embedding_batch_size: int = 256
    enable_embeddings: bool = True

    # Telegram
    telegram_api_id: int
    telegram_api_hash: str
    telegram_phone: str = ""
    telethon_session_path: str = "sessions/tgparser.session"
    groups: str = ""

    # Ingestion
    sync_interval_minutes: int = 15
    max_messages_per_sync: int = 1000
    chunk_max_tokens: int = 512

    # Retrieval
    top_k_retrieval: int = 50
    recency_boost_scale: float = 0.3  # 0 = disabled, 0.3 = moderate boost for recent content

    # MCP
    mcp_default_top_k: int = 5
    mcp_max_top_k: int = 20

    # General
    log_level: str = "INFO"
    port: int = 8000

    @property
    def groups_list(self) -> list[str | int]:
        if not self.groups:
            return []
        items = [g.strip() for g in self.groups.split(",") if g.strip()]
        result: list[str | int] = []
        for item in items:
            try:
                result.append(int(item))
            except ValueError:
                result.append(item)
        return result


@lru_cache
def get_settings() -> Settings:
    return Settings()
