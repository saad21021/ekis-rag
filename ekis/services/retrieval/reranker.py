"""
Service interface for the Reranker.

Re-scores retrieval candidates using a cross-encoder model
(Cohere Rerank or BGE Reranker) for higher precision.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ekis.schemas.internal.retrieval import RerankedResult, RetrievalCandidate


class IReranker(ABC):
    """
    Contract for cross-encoder reranking.

    Implementations wrap a specific reranking model/API and re-score
    retrieval candidates against the original query.
    """

    @abstractmethod
    async def rerank(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        *,
        top_n: int = 10,
    ) -> list[RerankedResult]:
        """
        Re-score and re-order retrieval candidates.

        The cross-encoder scores each (query, candidate.content) pair
        independently, producing a more precise ranking than the
        initial vector similarity scores.

        Args:
            query:      The original user query.
            candidates: Retrieval candidates from the vector search.
            top_n:      Number of top results to keep after reranking.

        Returns:
            Reranked results ordered by ``rerank_score`` descending,
            truncated to ``top_n``.
        """
        ...

    @property
    @abstractmethod
    def provider(self) -> str:
        """Identifier of the reranking provider (e.g. 'cohere', 'bge')."""
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Specific model identifier used for reranking."""
        ...
