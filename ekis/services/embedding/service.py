"""
Service interface for the Embedding Service.

Coordinates dense and sparse encoding to produce combined
``EmbeddingResult`` objects for each chunk.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ekis.domain.chunk import Chunk
from ekis.schemas.internal.embedding import EmbeddingResult, SparseVector


class IDenseEncoder(ABC):
    """
    Contract for dense embedding models (e.g. sentence-transformers).
    """

    @abstractmethod
    async def encode(self, texts: list[str]) -> list[list[float]]:
        """
        Encode a batch of texts into dense vectors.

        Args:
            texts: List of text strings to encode.

        Returns:
            List of dense vectors (each a list of floats).
        """
        ...

    @abstractmethod
    async def encode_query(self, query: str) -> list[float]:
        """
        Encode a single query string into a dense vector.

        Some models use asymmetric encoding (different prefixes for
        queries vs passages), so this is separate from ``encode()``.
        """
        ...

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """The dimensionality of produced dense vectors."""
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the underlying model."""
        ...


class ISparseEncoder(ABC):
    """
    Contract for sparse encoding models (e.g. BM25, SPLADE).
    """

    @abstractmethod
    async def encode(self, texts: list[str]) -> list[SparseVector]:
        """
        Encode a batch of texts into sparse vectors.

        Args:
            texts: List of text strings to encode.

        Returns:
            List of ``SparseVector`` objects with indices and values.
        """
        ...

    @abstractmethod
    async def encode_query(self, query: str) -> SparseVector:
        """
        Encode a single query string into a sparse vector.
        """
        ...


class IEmbeddingService(ABC):
    """
    Unified contract for producing dense + sparse embeddings.

    Combines ``IDenseEncoder`` and ``ISparseEncoder`` behind a single
    interface that the ingestion orchestrator and retrieval orchestrator
    can depend on.
    """

    @abstractmethod
    async def embed_chunks(
        self,
        chunks: list[Chunk],
    ) -> list[EmbeddingResult]:
        """
        Generate dense + sparse embeddings for a batch of chunks.

        Args:
            chunks: Enriched chunk domain objects.

        Returns:
            One ``EmbeddingResult`` per chunk, containing both vector types.
        """
        ...

    @abstractmethod
    async def embed_query(
        self,
        query: str,
    ) -> tuple[list[float], SparseVector]:
        """
        Generate dense + sparse embeddings for a query string.

        Returns:
            A tuple of (dense_vector, sparse_vector).
        """
        ...
