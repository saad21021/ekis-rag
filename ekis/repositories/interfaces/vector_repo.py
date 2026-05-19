"""
Abstract repository interface for Vector storage (Qdrant).

Defines the contract for upserting, searching, and managing vector
embeddings in the vector database. This is intentionally separate
from ``IChunkRepository`` because vector storage has fundamentally
different access patterns (ANN search vs relational queries).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
from uuid import UUID

from ekis.schemas.internal.chunk import ChunkWithScore
from ekis.schemas.internal.embedding import EmbeddingResult, SparseVector


class IVectorRepository(ABC):
    """
    Persistence contract for dense + sparse vector embeddings.

    All methods are async. The concrete implementation wraps the Qdrant
    async client and maps domain types to/from Qdrant's wire format.
    """

    # ── Upsert ──────────────────────────────────────────────────────

    @abstractmethod
    async def upsert_vectors(
        self,
        embeddings: list[EmbeddingResult],
        payloads: list[dict[str, Any]],
    ) -> None:
        """
        Upsert a batch of vector points into the collection.

        Each ``EmbeddingResult`` provides the dense and sparse vectors;
        the corresponding ``payload`` dict carries metadata fields
        (``document_id``, ``version_id``, ``section``, ``valid_from``, etc.)
        that power filtered search.

        Args:
            embeddings: Dense + sparse vectors keyed by ``chunk_id``.
            payloads:   Metadata dicts, positionally matched to ``embeddings``.
        """
        ...

    # ── Search ──────────────────────────────────────────────────────

    @abstractmethod
    async def hybrid_search(
        self,
        dense_vector: list[float],
        sparse_vector: SparseVector,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 20,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
    ) -> list[ChunkWithScore]:
        """
        Perform hybrid (dense + sparse) search with optional metadata filters.

        Uses Qdrant's native query API with named vectors and reciprocal
        rank fusion (RRF) or weighted combination.

        Args:
            dense_vector:   The dense query embedding.
            sparse_vector:  The sparse query embedding (BM25/SPLADE).
            filters:        Qdrant-compatible filter conditions.
            top_k:          Maximum number of results to return.
            dense_weight:   Weight for dense scoring.
            sparse_weight:  Weight for sparse scoring.

        Returns:
            Scored chunks ordered by ``combined_score`` descending.
        """
        ...

    @abstractmethod
    async def dense_search(
        self,
        dense_vector: list[float],
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 20,
    ) -> list[ChunkWithScore]:
        """
        Perform dense-only (semantic) vector search.

        Used when the ``QueryClassifier`` determines that a pure
        semantic search is optimal for the query.
        """
        ...

    # ── Delete ──────────────────────────────────────────────────────

    @abstractmethod
    async def delete_vectors(self, chunk_ids: list[UUID]) -> None:
        """
        Delete vector points by their chunk identifiers.
        """
        ...

    @abstractmethod
    async def delete_by_document(self, document_id: UUID) -> None:
        """
        Delete all vector points belonging to a document.

        Uses a payload filter on ``document_id``.
        """
        ...

    # ── Update payload ──────────────────────────────────────────────

    @abstractmethod
    async def update_payload(
        self,
        chunk_ids: list[UUID],
        payload_updates: dict[str, Any],
    ) -> None:
        """
        Update payload fields on existing vector points.

        Used by the validity engine to set ``stale = true`` or
        ``superseded = true`` on vectors without re-embedding.
        """
        ...

    # ── Collection management ───────────────────────────────────────

    @abstractmethod
    async def ensure_collection(self) -> None:
        """
        Create the Qdrant collection if it does not exist.

        Configures named vectors (dense + sparse), distance metric,
        and payload indices.
        """
        ...

    @abstractmethod
    async def get_collection_info(self) -> dict[str, Any]:
        """
        Return collection-level metadata (point count, config, etc.).

        Used by health checks and observability endpoints.
        """
        ...
