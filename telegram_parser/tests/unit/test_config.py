"""Unit tests for configuration."""
import os
from unittest.mock import patch

import pytest


def test_groups_list_empty():
    from src.config import Settings
    with patch.dict(os.environ, {
        "DATABASE_URL": "postgresql+asyncpg://test:test@localhost/test",
        "TELEGRAM_API_ID": "123",
        "TELEGRAM_API_HASH": "abc",
        "GROUPS": "",
    }, clear=False):
        s = Settings()
        assert s.groups_list == []


def test_groups_list_single():
    from src.config import Settings
    with patch.dict(os.environ, {
        "DATABASE_URL": "postgresql+asyncpg://test:test@localhost/test",
        "TELEGRAM_API_ID": "123",
        "TELEGRAM_API_HASH": "abc",
        "GROUPS": "mygroup",
    }, clear=False):
        s = Settings()
        assert s.groups_list == ["mygroup"]


def test_groups_list_mixed_ids_and_names():
    from src.config import Settings
    with patch.dict(os.environ, {
        "DATABASE_URL": "postgresql+asyncpg://test:test@localhost/test",
        "TELEGRAM_API_ID": "123",
        "TELEGRAM_API_HASH": "abc",
        "GROUPS": "123, mygroup, 456",
    }, clear=False):
        s = Settings()
        assert s.groups_list == [123, "mygroup", 456]


def test_default_ollama_settings():
    from src.config import Settings
    with patch.dict(os.environ, {
        "DATABASE_URL": "postgresql+asyncpg://test:test@localhost/test",
        "TELEGRAM_API_ID": "123",
        "TELEGRAM_API_HASH": "abc",
    }, clear=False):
        s = Settings()
        assert s.ollama_url == "http://localhost:11434"
        assert s.embedding_model == "qwen3-embedding:0.6b"
        assert s.embedding_dimensions == 1024
        assert s.embedding_batch_size == 256
