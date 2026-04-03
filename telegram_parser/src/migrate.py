"""Apply database migrations on startup using yoyo-migrations."""
import structlog
from yoyo import get_backend, read_migrations

log = structlog.get_logger(__name__)


def _sync_url(async_database_url: str) -> str:
    return async_database_url.replace("postgresql+asyncpg://", "postgresql://")


def run_migrations(async_database_url: str, migrations_path: str = "migrations") -> None:
    sync_url = _sync_url(async_database_url)
    backend = get_backend(sync_url)
    migrations = read_migrations(migrations_path)

    with backend.lock():
        to_apply = backend.to_apply(migrations)
        if to_apply:
            log.info("migrations_applying", count=len(to_apply))
            backend.apply_migrations(to_apply)
            log.info("migrations_applied", count=len(to_apply))
        else:
            log.info("migrations_up_to_date")
