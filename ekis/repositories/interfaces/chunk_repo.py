"""
Abstract repository interface for Chunk persistence.

Defines the contract for storing and querying chunk metadata in the
relational database (Postgres). Vector storage is handled separately
by ``IVectorRepository``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from uuid import UUID

from ekis.config.constants import StalenessReason
from ekis.schemas.internal.chunk import ChunkRecord


class IChunkRepository(ABC):
    """
    Persistence contract for chunk metadata.

    Chunks are stored relationally in Postgres for:
    - staleness/validity bookkeeping
    - joins with document metadata
    - bulk operations (flag stale, delete by document)

    The actual vector embeddings live in Qdrant via ``IVectorRepository``.
    """

    # ── Create ──────────────────────────────────────────────────────

    @abstractmethod
    async def store_chunks(self, chunks: list[ChunkRecord]) -> None:
        """
        Persist a batch of chunk records.

        This is called during ingestion after chunking and metadata
        enrichment are complete.

        Args:
            chunks: The chunk records to store. Each must have a unique
                    ``chunk_id``.

        Raises:
            DuplicateChunkError: If any ``chunk_id`` already exists.
        """
        ...

    # ── Read ────────────────────────────────────────────────────────

    @abstractmethod
    async def get_chunks_by_document(
        self,
        document_id: UUID,
        *,
        include_stale: bool = False,
    ) -> list[ChunkRecord]:
        """
        Retrieve all chunks belonging to a document.

        Args:
            document_id:   The parent document's identifier.
            include_stale: If ``False``, exclude chunks marked as stale.

        Returns:
            Chunks ordered by ``position`` ascending.
        """
        ...

    @abstractmethod
    async def get_chunks_by_version(
        self,
        version_id: UUID,
    ) -> list[ChunkRecord]:
        """
        Retrieve all chunks belonging to a specific document version.
        """
        ...

    @abstractmethod
    async def get_chunk(self, chunk_id: UUID) -> ChunkRecord | None:
        """
        Retrieve a single chunk by its identifier.
        """
        ...

    @abstractmethod
    async def get_chunks_by_ids(
        self,
        chunk_ids: list[UUID],
    ) -> list[ChunkRecord]:
        """
        Batch-retrieve chunks by a list of identifiers.

        Used by the citation linker to hydrate chunk metadata for
        evidence spans.
        """
        ...

    # ── Update ──────────────────────────────────────────────────────

    @abstractmethod
    async def flag_stale(
        self,
        chunk_ids: list[UUID],
        reason: StalenessReason,
    ) -> int:
        """
        Mark a batch of chunks as stale with the given reason.

        Args:
            chunk_ids: Identifiers of chunks to flag.
            reason:    Why these chunks are stale.

        Returns:
            The number of chunks actually updated.
        """
        ...

    @abstractmethod
    async def unflag_stale(self, chunk_ids: list[UUID]) -> int:
        """
        Remove the stale flag from a batch of chunks.

        Returns:
            The number of chunks actually updated.
        """
        ...

    # ── Delete ──────────────────────────────────────────────────────

    @abstractmethod
    async def delete_by_document(self, document_id: UUID) -> int:
        """
        Delete all chunks belonging to a document.

        Returns:
            The number of chunks deleted.
        """
        ...

    @abstractmethod
    async def delete_by_version(self, version_id: UUID) -> int:
        """
        Delete all chunks belonging to a specific document version.

        Returns:
            The number of chunks deleted.
        """
        ...
