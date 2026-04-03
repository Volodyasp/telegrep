"""Unit tests for the Ollama embedder client."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.ingestion.embedder import OllamaEmbedder


@pytest.fixture
def embedder():
    return OllamaEmbedder(ollama_url="http://test:11434", model="test-model", dimensions=1024, batch_size=2)


def make_response(n: int, dim: int = 1024) -> dict:
    return {
        "data": [{"embedding": [0.1] * dim, "index": i} for i in range(n)],
        "model": "test-model",
    }


@pytest.mark.asyncio
async def test_embed_texts_returns_correct_shape(embedder):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.raise_for_status = MagicMock()
    mock_response.json = MagicMock(return_value=make_response(2))

    embedder._client = AsyncMock()
    embedder._client.post = AsyncMock(return_value=mock_response)

    result = await embedder.embed_texts(["hello", "world"])
    assert len(result) == 2
    assert len(result[0]) == 1024


@pytest.mark.asyncio
async def test_embed_texts_empty_input(embedder):
    result = await embedder.embed_texts([])
    assert result == []


@pytest.mark.asyncio
async def test_embed_query_returns_single_vector(embedder):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.raise_for_status = MagicMock()
    mock_response.json = MagicMock(return_value=make_response(1))

    embedder._client = AsyncMock()
    embedder._client.post = AsyncMock(return_value=mock_response)

    result = await embedder.embed_query("test")
    assert len(result) == 1024


@pytest.mark.asyncio
async def test_embed_texts_batching(embedder):
    """With batch_size=2, 3 texts should produce 2 HTTP calls."""
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()

    call_count = 0

    async def mock_post(url, json):
        nonlocal call_count
        call_count += 1
        n = len(json["input"])
        mock_response.json = MagicMock(return_value=make_response(n))
        return mock_response

    embedder._client = AsyncMock()
    embedder._client.post = AsyncMock(side_effect=mock_post)

    result = await embedder.embed_texts(["a", "b", "c"])
    assert len(result) == 3
    assert call_count == 2  # batch_size=2: [a,b] + [c]


@pytest.mark.asyncio
async def test_health_check_success(embedder):
    mock_response = MagicMock()
    mock_response.status_code = 200

    embedder._client = AsyncMock()
    embedder._client.get = AsyncMock(return_value=mock_response)

    assert await embedder.health_check() is True


@pytest.mark.asyncio
async def test_health_check_failure(embedder):
    embedder._client = AsyncMock()
    embedder._client.get = AsyncMock(side_effect=Exception("connection refused"))

    assert await embedder.health_check() is False
