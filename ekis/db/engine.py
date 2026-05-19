"""
Async SQLAlchemy engine factory for EKIS.

Creates a single ``AsyncEngine`` with connection pooling configured
from application settings. The engine is shared across the entire
application lifetime and disposed during shutdown.
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from ekis.config.settings import Settings


def create_engine(settings: Settings) -> AsyncEngine:
    """
    Create and return an async SQLAlchemy engine.

    The engine is configured with:
    - Connection pooling (pool_size + max_overflow)
    - Pool pre-ping (detect stale connections)
    - Optional SQL echo for debugging

    Args:
        settings: Application settings with PostgreSQL DSN and pool config.

    Returns:
        A configured ``AsyncEngine`` instance.
    """
    return create_async_engine(
        settings.postgres_dsn,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
        pool_timeout=settings.postgres_pool_timeout,
        pool_pre_ping=True,
        echo=settings.postgres_echo_sql,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """
    Create an async session factory bound to the given engine.

    Sessions produced by this factory:
    - Are scoped to a single unit of work (request or task)
    - Do not auto-commit or auto-flush
    - Expire instances on commit to prevent stale reads

    Args:
        engine: The async engine to bind sessions to.

    Returns:
        An ``async_sessionmaker`` that produces ``AsyncSession`` instances.
    """
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=True,
        autocommit=False,
        autoflush=False,
    )
