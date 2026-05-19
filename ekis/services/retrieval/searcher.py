"""
Service interface for the Hybrid Searcher.

Wraps the vector repository to execute hybrid (dense + sparse)
or pure semantic searches based on the classified query intent.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ekis.domain.query import ClassifiedQuery
from ekis.schemas.internal.chunk import ChunkWithScore
from ekis.schemas.requests.search import SearchFilters


class IHybridSearcher(ABC):
    """
    Contract for hybrid vector search.

    Implementations translate ``ClassifiedQuery`` + ``SearchFilters``
    into the appropriate ``IVectorRepository`` call and return scored chunks.
    """

    @abstractmethod
    async def search(
        self,
        classified_query: ClassifiedQuery,
        dense_vector: list[float],
        sparse_vector: object,
        *,
        filters: SearchFilters | None = None,
        top_k: int = 20,
    ) -> list[ChunkWithScore]:
        """
        Execute a hybrid or semantic-only search.

        The search strategy is determined by ``classified_query.intent``:
        - ``HYBRID``: Uses both dense and sparse vectors with configured weights.
        - ``SEMANTIC``: Uses dense vector only.

        Args:
            classified_query: The classified query with intent and weights.
            dense_vector:     Dense query embedding.
            sparse_vector:    Sparse query embedding.
            filters:          Optional metadata filters.
            top_k:            Maximum number of results.

        Returns:
            Scored chunks ordered by combined score descending.
        """
        ...
