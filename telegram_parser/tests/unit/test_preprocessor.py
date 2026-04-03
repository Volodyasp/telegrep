"""Unit tests for the ingestion preprocessor."""
from datetime import datetime, timezone

from src.ingestion.parser import RawMessage
from src.ingestion.preprocessor import chunk_messages, clean_html, compute_hash, filter_empty, group_thread_chain, preprocess
from src.ingestion.preprocessor import ProcessedMessage


def make_msg(message_id: int, text: str, group_id: int = 1, group_name: str = "test_group", reply_to_msg_id: int | None = None) -> RawMessage:
    return RawMessage(
        group_id=group_id, group_name=group_name, message_id=message_id,
        date=datetime(2024, 1, 1, tzinfo=timezone.utc),
        author_id=None, author_username=None, author_name=None,
        text=text, reply_to_msg_id=reply_to_msg_id, views=None, forwards=None,
    )


class TestCleanHtml:
    def test_strips_html_tags(self):
        result = clean_html("<b>Hello</b> <i>World</i>")
        assert "Hello" in result
        assert "World" in result
        assert "<b>" not in result

    def test_plain_text_unchanged(self):
        assert clean_html("Hello café résumé") == "Hello café résumé"

    def test_unicode_stripped_from_html(self):
        assert "News" in clean_html("<b>News</b> about apartments")

    def test_spanish_text(self):
        assert "ciudadanía" in clean_html("<b>Noticias</b> de ciudadanía española")


class TestComputeHash:
    def test_deterministic(self):
        assert compute_hash("test") == compute_hash("test")

    def test_different_texts(self):
        assert compute_hash("hello") != compute_hash("world")

    def test_returns_64_hex(self):
        assert len(compute_hash("test")) == 64


class TestFilterEmpty:
    def test_removes_empty(self):
        msgs = [make_msg(1, ""), make_msg(2, "   "), make_msg(3, "real")]
        assert len(filter_empty(msgs)) == 1

    def test_keeps_non_empty(self):
        assert len(filter_empty([make_msg(1, "a"), make_msg(2, "b")])) == 2


class TestGroupThreadChain:
    def test_standalone_is_single(self):
        result = group_thread_chain([make_msg(1, "standalone")])
        assert result[0].chunk_type == "single"

    def test_reply_becomes_thread_chain(self):
        msgs = [make_msg(1, "Parent"), make_msg(2, "Reply", reply_to_msg_id=1)]
        reply = [r for r in group_thread_chain(msgs) if r.message_id == 2][0]
        assert reply.chunk_type == "thread_chain"
        assert "[Context]:" in reply.text and "[Reply]:" in reply.text

    def test_reply_to_missing_parent_is_single(self):
        result = group_thread_chain([make_msg(2, "Reply", reply_to_msg_id=999)])
        assert result[0].chunk_type == "single"

    def test_content_hash_computed(self):
        result = group_thread_chain([make_msg(1, "hello")])
        assert len(result[0].content_hash) == 64


def _make_processed(mid: int, text: str, group_id: int = 1, group_name: str = "g") -> ProcessedMessage:
    return ProcessedMessage(
        group_id=group_id, group_name=group_name, message_id=mid,
        date=datetime(2024, 1, 1, 0, mid, tzinfo=timezone.utc),
        author_id=None, author_username=f"user{mid}", author_name=None,
        text=text, reply_to_msg_id=None, views=None, forwards=None,
        content_hash=compute_hash(text), chunk_type="single",
    )


class TestChunkMessages:
    def test_basic_chunking(self):
        msgs = [_make_processed(1, "Hello world"), _make_processed(2, "Another message")]
        chunks = chunk_messages(msgs, max_tokens=100)
        assert len(chunks) == 1
        assert chunks[0].message_count == 2
        assert chunks[0].first_message_id == 1
        assert chunks[0].last_message_id == 2
        assert chunks[0].message_ids == [1, 2]

    def test_split_on_max_tokens(self):
        msgs = [_make_processed(i, f"word{i} " * 30) for i in range(1, 5)]
        chunks = chunk_messages(msgs, max_tokens=40)
        assert len(chunks) > 1

    def test_single_large_message(self):
        msgs = [_make_processed(1, "word " * 1000)]
        chunks = chunk_messages(msgs, max_tokens=100)
        assert len(chunks) == 1
        assert chunks[0].message_count == 1

    def test_empty_input(self):
        assert chunk_messages([], max_tokens=100) == []

    def test_multi_group_partitioned(self):
        msgs = [_make_processed(1, "A msg", group_id=100, group_name="A"),
                _make_processed(2, "B msg", group_id=200, group_name="B")]
        chunks = chunk_messages(msgs, max_tokens=1000)
        assert len(chunks) == 2
        assert {c.group_id for c in chunks} == {100, 200}

    def test_content_hash_deterministic(self):
        msgs = [_make_processed(1, "Test")]
        c1 = chunk_messages(msgs, max_tokens=100)
        c2 = chunk_messages(msgs, max_tokens=100)
        assert c1[0].content_hash == c2[0].content_hash


class TestPreprocess:
    def test_end_to_end(self):
        msgs = [make_msg(1, ""), make_msg(2, "<b>News item</b>"), make_msg(3, "Comment", reply_to_msg_id=2)]
        result = preprocess(msgs)
        assert len(result) == 2
        reply = [r for r in result if r.message_id == 3][0]
        assert reply.chunk_type == "thread_chain"
