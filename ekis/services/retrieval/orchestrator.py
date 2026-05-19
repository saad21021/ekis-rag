"""
Service interface for the Retrieval Orchestrator.

Coordinates query classification → hybrid search → validity filtering
→ reranking → conflict detection. This pipeline operates independently
of the LLM generation layer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ekis.schemas.internal.chunk import ChunkWithScore
from ekis.schemas.internal.retrieval import RetrievalCandidate
from ekis.schemas.requests.search import SearchFilters
from ekis.schemas.responses.search import RetrievalResult


class IRetrievalOrchestrator(ABC):
    """
    Contract for the retrieval pipeline coordinator.

    The orchestrator produces a self-contained ``RetrievalResult``
    that can be consumed by the generation layer OR returned directly
    for retrieval-only use cases.
    """

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        *,
        filters: SearchFilters | None = None,
        top_k: int = 10,
        include_conflicts: bool = True,
    ) -> RetrievalResult:
        """
        Execute the full retrieval pipeline.

        Steps:
        1. Classify query intent (semantic vs hybrid)
        2. Generate query embeddings (dense + sparse)
        3. Execute hybrid or dense search via ``IVectorRepository``
        4. Apply validity/staleness filtering via ``ValidityEngine``
        5. Rerank top candidates via ``Reranker``
        6. Detect conflicts via ``ConflictDetector``

        Args:
            query:             Natural-language search query.
            filters:           Optional metadata and temporal filters.
            top_k:             Number of final results after reranking.
            include_conflicts: Whether to detect cross-version conflicts.

        Returns:
            A complete ``RetrievalResult`` with candidates, conflicts,
            and timing metrics.
        """
        ...

    @abstractmethod
    async def retrieve_raw(
        self,
        query: str,
        *,
        top_k: int = 20,
    ) -> list[ChunkWithScore]:
        """
        Execute a raw vector search without reranking or validity filtering.

        Useful for debugging, benchmarking, and internal tooling.

        Args:
            query:  Natural-language search query.
            top_k:  Number of results to return.

        Returns:
            Scored chunks directly from the vector store.
        """
        ...
