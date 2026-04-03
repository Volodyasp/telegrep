import asyncio
from dataclasses import dataclass
from datetime import datetime

import structlog
from telethon import TelegramClient
from telethon.errors import FloodWaitError
from telethon.tl.types import User

log = structlog.get_logger(__name__)

MAX_FLOOD_RETRIES = 5


def _fetch_id_progress(latest_message_id: int, chat_top_message_id: int | None) -> float | None:
    if chat_top_message_id is None or chat_top_message_id <= 0:
        return None
    return round(min(1.0, max(0.0, latest_message_id / chat_top_message_id)), 4)


@dataclass
class RawMessage:
    group_id: int
    group_name: str
    message_id: int
    date: datetime
    author_id: int | None
    author_username: str | None
    author_name: str | None
    text: str
    reply_to_msg_id: int | None
    views: int | None
    forwards: int | None


class TelegramParser:
    def __init__(self, client: TelegramClient) -> None:
        self._client = client

    async def connect(self) -> None:
        await self._client.connect()
        if not await self._client.is_user_authorized():
            raise RuntimeError(
                "Telegram session is not authorized. "
                "Run 'python -m src.ingestion.auth' first."
            )
        me = await self._client.get_me()
        log.info("telegram_connected", user=getattr(me, "username", None))

    async def disconnect(self) -> None:
        await self._client.disconnect()

    async def resolve_group(self, group: int | str) -> tuple[int, str]:
        try:
            entity = await self._client.get_entity(group)
        except Exception as e:
            raise ValueError(
                f"Cannot resolve Telegram group '{group}': {e}"
            ) from e
        return entity.id, getattr(entity, "title", str(group))

    async def get_newest_message_id(self, group: int | str) -> int | None:
        """Highest message id in the chat (newest). Used for backlog estimates."""
        entity = await self._client.get_entity(group)
        group_name = getattr(entity, "title", str(group))
        async for msg in self._client.iter_messages(entity, limit=1):
            log.debug("telegram_newest_id", group=group_name, message_id=msg.id)
            return msg.id
        return None

    async def fetch_history(
        self,
        group: int | str,
        min_id: int = 0,
        limit: int | None = None,
        *,
        chat_top_message_id: int | None = None,
    ) -> list[RawMessage]:
        entity = await self._client.get_entity(group)
        group_id: int = entity.id
        group_name: str = getattr(entity, "title", str(group))

        log.debug(
            "telegram_fetch_start",
            group=group_name,
            resume_after_message_id=min_id,
            max_messages_this_fetch=limit,
            progress=_fetch_id_progress(min_id, chat_top_message_id),
        )

        messages: list[RawMessage] = []
        current_min_id = min_id

        try:
            for retry in range(MAX_FLOOD_RETRIES + 1):
                try:
                    remaining = None if limit is None else max(0, limit - len(messages))
                    if remaining == 0:
                        break

                    async for msg in self._client.iter_messages(
                        entity, limit=remaining, min_id=current_min_id, reverse=True,
                    ):
                        if not msg.text:
                            continue

                        author_id = author_username = author_name = None
                        if isinstance(msg.sender, User):
                            author_id = msg.sender.id
                            author_username = msg.sender.username
                            first = msg.sender.first_name or ""
                            last = msg.sender.last_name or ""
                            author_name = f"{first} {last}".strip() or None

                        messages.append(
                            RawMessage(
                                group_id=group_id, group_name=group_name,
                                message_id=msg.id, date=msg.date,
                                author_id=author_id, author_username=author_username,
                                author_name=author_name, text=msg.text,
                                reply_to_msg_id=msg.reply_to_msg_id,
                                views=getattr(msg, "views", None),
                                forwards=getattr(msg, "forwards", None),
                            )
                        )

                        if len(messages) % 500 == 0:
                            log.debug(
                                "telegram_fetch_progress",
                                group=group_name,
                                messages_with_text=len(messages),
                                latest_message_id=msg.id,
                                progress=_fetch_id_progress(msg.id, chat_top_message_id),
                            )

                    break

                except FloodWaitError as e:
                    log.warning("flood_wait", seconds=e.seconds, group=group_name, retry=retry)
                    await asyncio.sleep(e.seconds)
                    if messages:
                        current_min_id = messages[-1].message_id
            else:
                # for-loop completed without break — all retries exhausted
                log.error(
                    "fetch_flood_retries_exhausted",
                    group=group_name,
                    retries=MAX_FLOOD_RETRIES,
                    messages_collected=len(messages),
                )
                raise RuntimeError(
                    f"Flood retries exhausted for group '{group_name}' after "
                    f"{MAX_FLOOD_RETRIES} retries ({len(messages)} messages collected)"
                )
        except Exception:
            log.error(
                "fetch_interrupted",
                group=group_name,
                messages_collected=len(messages),
                exc_info=True,
            )
            raise

        hi = messages[-1].message_id if messages else None
        log.debug(
            "telegram_fetch_done",
            group=group_name,
            messages_with_text=len(messages),
            highest_message_id=hi,
            progress=_fetch_id_progress(hi, chat_top_message_id) if hi is not None else None,
        )
        return messages
