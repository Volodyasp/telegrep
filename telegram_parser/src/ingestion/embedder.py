"""Ollama embedding client — async HTTP calls to /v1/embeddings (OpenAI-compatible)."""
import structlog
import httpx

log = structlog.get_logger(__name__)


class OllamaEmbedder:
    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        model: str = "qwen3-embedding:0.6b",
        dimensions: int = 1024,
        batch_size: int = 256,
    ) -> None:
        self._url = ollama_url.rstrip("/")
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            resp = await self._client.post(
                f"{self._url}/v1/embeddings",
                json={"model": self._model, "input": batch, "dimensions": self._dimensions},
            )
            resp.raise_for_status()
            data = resp.json()
            # Sort by index to guarantee order matches input
            items = sorted(data["data"], key=lambda x: x["index"])
            all_embeddings.extend([item["embedding"] for item in items])

        return all_embeddings

    async def embed_query(self, query: str) -> list[float]:
        results = await self.embed_texts([query])
        return results[0]

    async def health_check(self) -> bool:
        try:
            resp = await self._client.get(f"{self._url}/api/tags", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def close(self) -> None:
        await self._client.aclose()
