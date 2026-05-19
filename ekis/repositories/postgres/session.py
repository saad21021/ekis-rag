"""
Async session management for PostgreSQL repositories.

Provides a request-scoped async session via an async context manager
and a FastAPI-compatible dependency function.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


@asynccontextmanager
async def get_session(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncGenerator[AsyncSession, None]:
    """
    Async context manager that yields a scoped ``AsyncSession``.

    The session is committed on successful exit and rolled back on
    exception. Always closed on exit.

    Args:
        session_factory: The session factory created by ``create_session_factory()``.

    Yields:
        A fresh ``AsyncSession`` scoped to the context.
    """
    session = session_factory()
    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()


async def get_db_session(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI-compatible dependency that yields a request-scoped session.

    Usage in ``api/deps.py``::

        async def get_session(
            factory: Annotated[async_sessionmaker, Depends(get_session_factory)],
        ) -> AsyncGenerator[AsyncSession, None]:
            async with get_session(factory) as session:
                yield session

    Args:
        session_factory: The session factory to use.

    Yields:
        A fresh ``AsyncSession`` scoped to the request.
    """
    async with get_session(session_factory) as session:
        yield session
