"""Unit tests for the migration runner."""
from unittest.mock import MagicMock, patch

import pytest


def test_url_conversion():
    from src.migrate import _sync_url
    assert _sync_url("postgresql+asyncpg://user:pass@host/db") == "postgresql://user:pass@host/db"


def test_url_conversion_no_change():
    from src.migrate import _sync_url
    assert _sync_url("postgresql://user:pass@host/db") == "postgresql://user:pass@host/db"


@patch("src.migrate.read_migrations")
@patch("src.migrate.get_backend")
def test_run_migrations_applies_pending(mock_get_backend, mock_read_migrations):
    from src.migrate import run_migrations

    mock_backend = MagicMock()
    mock_get_backend.return_value = mock_backend
    mock_backend.lock.return_value.__enter__ = MagicMock(return_value=mock_backend)
    mock_backend.lock.return_value.__exit__ = MagicMock(return_value=False)

    pending = [MagicMock(), MagicMock()]
    mock_backend.to_apply.return_value = pending
    mock_read_migrations.return_value = MagicMock()

    run_migrations("postgresql+asyncpg://user:pass@host/db", "migrations")

    mock_get_backend.assert_called_once_with("postgresql://user:pass@host/db")
    mock_backend.apply_migrations.assert_called_once_with(pending)


@patch("src.migrate.read_migrations")
@patch("src.migrate.get_backend")
def test_run_migrations_skips_when_nothing_pending(mock_get_backend, mock_read_migrations):
    from src.migrate import run_migrations

    mock_backend = MagicMock()
    mock_get_backend.return_value = mock_backend
    mock_backend.lock.return_value.__enter__ = MagicMock(return_value=mock_backend)
    mock_backend.lock.return_value.__exit__ = MagicMock(return_value=False)
    mock_backend.to_apply.return_value = []
    mock_read_migrations.return_value = MagicMock()

    run_migrations("postgresql+asyncpg://user:pass@host/db", "migrations")

    mock_backend.apply_migrations.assert_not_called()
