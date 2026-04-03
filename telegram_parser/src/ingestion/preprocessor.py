import hashlib
import re
import warnings
from dataclasses import dataclass
from datetime import datetime

from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

from src.ingestion.parser import RawMessage


@dataclass
class ProcessedMessage:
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
    content_hash: str
    chunk_type: str = "single"


def clean_html(text: str) -> str:
    soup = BeautifulSoup(text, "html.parser")
    cleaned = soup.get_text(separator="\n")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned.strip()


def compute_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def filter_empty(messages: list[RawMessage]) -> list[RawMessage]:
    return [m for m in messages if m.text and m.text.strip()]


def group_thread_chain(
    messages: list[RawMessage],
    parent_texts: dict[int, str] | None = None,
) -> list[ProcessedMessage]:
    """Build thread chains. parent_texts provides texts of parents from previous syncs."""
    msg_index: dict[int, RawMessage] = {m.message_id: m for m in messages}
    parent_texts = parent_texts or {}
    result: list[ProcessedMessage] = []

    for msg in messages:
        parent_text = None
        if msg.reply_to_msg_id:
            if msg.reply_to_msg_id in msg_index:
                parent_text = msg_index[msg.reply_to_msg_id].text
            elif msg.reply_to_msg_id in parent_texts:
                parent_text = parent_texts[msg.reply_to_msg_id]

        if parent_text:
            combined = f"[Context]: {clean_html(parent_text)}\n[Reply]: {clean_html(msg.text)}"
            chunk_type = "thread_chain"
        else:
            combined = clean_html(msg.text)
            chunk_type = "single"

        result.append(
            ProcessedMessage(
                group_id=msg.group_id, group_name=msg.group_name,
                message_id=msg.message_id, date=msg.date,
                author_id=msg.author_id, author_username=msg.author_username,
                author_name=msg.author_name, text=combined,
                reply_to_msg_id=msg.reply_to_msg_id, views=msg.views,
                forwards=msg.forwards, content_hash=compute_hash(combined),
                chunk_type=chunk_type,
            )
        )

    return result


def preprocess(
    messages: list[RawMessage],
    parent_texts: dict[int, str] | None = None,
) -> list[ProcessedMessage]:
    return group_thread_chain(filter_empty(messages), parent_texts=parent_texts)


# ── Chunking ──


@dataclass
class MessageChunk:
    group_id: int
    group_name: str
    first_message_id: int
    last_message_id: int
    message_ids: list[int]
    message_count: int
    date_from: datetime
    date_to: datetime
    text: str
    content_hash: str
    token_count: int


def _format_message_for_chunk(msg: ProcessedMessage) -> str:
    author = msg.author_username or msg.author_name or "unknown"
    ts = msg.date.strftime("%Y-%m-%d %H:%M")
    return f"[@{author}, {ts}]: {msg.text}"


def _flush_chunk(group_id: int, group_name: str, buffer: list[ProcessedMessage], texts: list[str], token_count: int) -> MessageChunk:
    combined = "\n".join(texts)
    mids = [m.message_id for m in buffer]
    return MessageChunk(
        group_id=group_id,
        group_name=group_name,
        first_message_id=buffer[0].message_id,
        last_message_id=buffer[-1].message_id,
        message_ids=mids,
        message_count=len(buffer),
        date_from=buffer[0].date,
        date_to=buffer[-1].date,
        text=combined,
        content_hash=compute_hash(combined),
        token_count=token_count,
    )


def chunk_messages(messages: list[ProcessedMessage], max_tokens: int = 512) -> list[MessageChunk]:
    """Group consecutive messages into chunks of ~max_tokens without splitting messages."""
    if not messages:
        return []

    # Partition by group_id, sort by date within each group
    groups: dict[int, list[ProcessedMessage]] = {}
    for msg in messages:
        groups.setdefault(msg.group_id, []).append(msg)

    chunks: list[MessageChunk] = []

    for group_id, group_msgs in groups.items():
        group_msgs.sort(key=lambda m: m.date)
        group_name = group_msgs[0].group_name

        buffer: list[ProcessedMessage] = []
        buffer_texts: list[str] = []
        buffer_tokens = 0

        for msg in group_msgs:
            formatted = _format_message_for_chunk(msg)
            msg_tokens = len(formatted.split())

            if buffer_tokens + msg_tokens > max_tokens and buffer:
                chunks.append(_flush_chunk(group_id, group_name, buffer, buffer_texts, buffer_tokens))
                buffer = []
                buffer_texts = []
                buffer_tokens = 0

            buffer.append(msg)
            buffer_texts.append(formatted)
            buffer_tokens += msg_tokens

        if buffer:
            chunks.append(_flush_chunk(group_id, group_name, buffer, buffer_texts, buffer_tokens))

    return chunks
