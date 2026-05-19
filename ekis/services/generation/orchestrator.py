"""
Service interface for the Generation Orchestrator.

Coordinates evidence assembly, grounded prompt construction,
LLM invocation, and citation linking. This is the top-level
entry point for the generation layer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ekis.schemas.internal.retrieval import ConflictGroup, RetrievalCandidate
from ekis.schemas.responses.search import CitedAnswer


class IGenerationOrchestrator(ABC):
    """
    Contract for the grounded generation pipeline.

    Implementations coordinate:
    1. ``GroundedGenerator`` — prompt assembly with numbered evidence
    2. ``LLMAdapter`` — model invocation
    3. ``CitationLinker`` — marker-to-chunk mapping
    """

    @abstractmethod
    async def generate(
        self,
        query: str,
        evidence: list[RetrievalCandidate],
        *,
        conflicts: list[ConflictGroup] | None = None,
    ) -> CitedAnswer:
        """
        Produce a citation-constrained, grounded answer.

        If ``conflicts`` are provided, the prompt instructs the LLM to
        acknowledge and present both sides of each conflict transparently.

        Args:
            query:     The original user query.
            evidence:  Reranked retrieval candidates (the evidence base).
            conflicts: Optional conflict groups to surface in the answer.

        Returns:
            A ``CitedAnswer`` with inline citation markers and a full
            citation list mapping markers to chunk evidence.

        Raises:
            GenerationError: If the LLM call fails after retries.
            EmptyEvidenceError: If ``evidence`` is empty.
        """
        ...
