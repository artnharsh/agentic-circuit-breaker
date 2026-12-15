"""
Storage — db.py

SQLAlchemy async database session factory with lightweight SQLite column
migration so existing DB files stay compatible when new telemetry fields are added.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from engine.config import get_settings
from engine.storage.models import Base

logger = logging.getLogger(__name__)

_engine = None
_session_factory: async_sessionmaker | None = None

_SQLITE_MIGRATIONS: dict[str, dict[str, str]] = {
    "runs": {
        "circuit_breaker_enabled": "BOOLEAN NOT NULL DEFAULT 0",
        "circuit_breaker_source": "VARCHAR(64)",
        "trigger_iteration": "INTEGER",
        "llm_provider": "VARCHAR(32)",
        "llm_model": "VARCHAR(128)",
        "duration_ms": "FLOAT",
        "node_reports_json": "TEXT",
    },
    "iteration_logs": {
        "call_count": "INTEGER",
        "similarity": "FLOAT",
    },
}


def _get_db_url() -> str:
    """Return the database URL, ensuring parent directories exist for SQLite."""
    settings = get_settings()
    url = settings.db_url

    if "sqlite" in url:
        parts = url.split("///")
        if len(parts) == 2:
            db_path = Path(parts[1])
            db_path.parent.mkdir(parents=True, exist_ok=True)

    return url


def get_engine():
    """Return (or create) the async SQLAlchemy engine singleton."""
    global _engine
    if _engine is None:
        url = _get_db_url()
        _engine = create_async_engine(
            url,
            echo=False,
            future=True,
            pool_pre_ping=True,
        )
        logger.info(f"Database engine created: {url}")
    return _engine


def get_session_factory() -> async_sessionmaker:
    """Return (or create) the async session factory singleton."""
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=True,
            autocommit=False,
        )
    return _session_factory


async def _migrate_sqlite_columns(conn) -> None:
    """Add any newly introduced columns to existing SQLite tables safely."""
    for table_name, columns in _SQLITE_MIGRATIONS.items():
        res = await conn.execute(text(f"PRAGMA table_info({table_name})"))
        existing = {row[1] for row in res.fetchall()}
        if not existing:
            continue
        for col_name, col_ddl in columns.items():
            if col_name not in existing:
                await conn.execute(
                    text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_ddl}")
                )
                logger.info(f"[DB] Added column {table_name}.{col_name}")


async def init_db() -> None:
    """Create all tables and apply additive SQLite column migrations."""
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        if "sqlite" in _get_db_url():
            await _migrate_sqlite_columns(conn)
    logger.info("Database tables initialized.")


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency — yields an async DB session per request."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
