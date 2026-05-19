"""
Qdrant async client factory for EKIS.

Provides a managed Qdrant client lifecycle:
- Creates a single ``AsyncQdrantClient`` from application settings
- Exposes a factory function compatible with FastAPI Depends()
- Handles graceful shutdown via ``close()``
"""

from __future__ import annotations

from qdrant_client import AsyncQdrantClient

from ekis.config.settings import Settings


def create_qdrant_client(settings: Settings) -> AsyncQdrantClient:
    """
    Create and return an async Qdrant client.

    The client connects via gRPC (preferred for performance) or REST
    depending on configuration. For Qdrant Cloud, set ``qdrant_api_key``.

    Args:
        settings: Application settings with Qdrant connection config.

    Returns:
        A configured ``AsyncQdrantClient`` instance.
    """
    return AsyncQdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        grpc_port=settings.qdrant_grpc_port,
        api_key=settings.qdrant_api_key,
        prefer_grpc=settings.qdrant_prefer_grpc,
        timeout=settings.qdrant_timeout,
    )


async def close_qdrant_client(client: AsyncQdrantClient) -> None:
    """
    Gracefully close the Qdrant client connection.

    Called during application shutdown in the lifespan hook.

    Args:
        client: The client instance to close.
    """
    await client.close()
