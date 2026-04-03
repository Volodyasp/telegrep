"""Unit tests for the Telegram parser."""
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

from src.ingestion.parser import MAX_FLOOD_RETRIES, TelegramParser


def make_mock_message(msg_id: int, text: str = "hello") -> MagicMock:
    msg = MagicMock()
    msg.id = msg_id
    msg.text = text
    msg.date = datetime(2024, 1, 1, tzinfo=timezone.utc)
    msg.sender = None
    msg.reply_to_msg_id = None
    type(msg).views = PropertyMock(return_value=None)
    type(msg).forwards = PropertyMock(return_value=None)
    return msg


def make_mock_entity(entity_id: int = 1, title: str = "TestGroup") -> MagicMock:
    entity = MagicMock()
    entity.id = entity_id
    entity.title = title
    return entity


@pytest.fixture
def mock_client():
    client = AsyncMock()
    client.connect = AsyncMock()
    client.is_user_authorized = AsyncMock(return_value=True)
    client.get_me = AsyncMock(return_value=MagicMock(username="testbot"))
    client.get_entity = AsyncMock(return_value=make_mock_entity())
    return client


@pytest.mark.asyncio
async def test_fetch_history_returns_messages(mock_client):
    msgs = [make_mock_message(1, "first"), make_mock_message(2, "second")]

    async def mock_iter(*args, **kwargs):
        for m in msgs:
            yield m

    mock_client.iter_messages = MagicMock(return_value=mock_iter())

    parser = TelegramParser(mock_client)
    result = await parser.fetch_history("test_group")

    assert len(result) == 2
    assert result[0].message_id == 1
    assert result[1].text == "second"


@pytest.mark.asyncio
async def test_fetch_history_raises_on_flood_exhaustion(mock_client):
    """After MAX_FLOOD_RETRIES, RuntimeError should be raised."""
    from telethon.errors import FloodWaitError

    call_count = 0

    async def mock_iter(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        raise FloodWaitError(request=None, capture=1)
        yield  # make it an async generator

    mock_client.iter_messages = MagicMock(side_effect=lambda *a, **kw: mock_iter())

    parser = TelegramParser(mock_client)

    with patch("src.ingestion.parser.asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(RuntimeError, match="Flood retries exhausted"):
            await parser.fetch_history("test_group")


@pytest.mark.asyncio
async def test_resolve_group_wraps_errors(mock_client):
    """Telethon errors should be wrapped as ValueError."""
    mock_client.get_entity = AsyncMock(side_effect=Exception("entity not found"))

    parser = TelegramParser(mock_client)

    with pytest.raises(ValueError, match="Cannot resolve Telegram group"):
        await parser.resolve_group("bad_group")


@pytest.mark.asyncio
async def test_connect_raises_if_not_authorized(mock_client):
    mock_client.is_user_authorized = AsyncMock(return_value=False)
    parser = TelegramParser(mock_client)
    with pytest.raises(RuntimeError, match="not authorized"):
        await parser.connect()


@pytest.mark.asyncio
async def test_disconnect(mock_client):
    parser = TelegramParser(mock_client)
    await parser.disconnect()
    mock_client.disconnect.assert_called_once()


@pytest.mark.asyncio
async def test_fetch_history_skips_empty_text(mock_client):
    msgs = [make_mock_message(1, ""), make_mock_message(2, "real")]

    async def mock_iter(*args, **kwargs):
        for m in msgs:
            yield m

    mock_client.iter_messages = MagicMock(return_value=mock_iter())

    parser = TelegramParser(mock_client)
    result = await parser.fetch_history("test_group")

    assert len(result) == 1
    assert result[0].message_id == 2
