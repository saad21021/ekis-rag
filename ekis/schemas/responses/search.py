"""
Pydantic v2 response schemas for search / retrieval endpoints.

These schemas define the shape of HTTP responses returned by the
search endpoint, including retrieved chunks, citations, conflict
groups, and the final grounded answer.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from ekis.config.constants import ConflictSeverity, QueryIntent


class EvidenceSpanResponse(BaseModel):
    """Wire representation of an evidence span within a citation."""

    model_config = ConfigDict(frozen=True)

    chunk_id: UUID
    text: str
    start_char: int = 0
    end_char: int = 0
    relevance: float = 0.0


class CitationResponse(BaseModel):
    """Wire representation of a single citation in the generated answer."""

    model_config = ConfigDict(frozen=True)

    marker: str = Field(description="In-text marker, e.g. '[1]'.")
    claim_text: str = Field(description="The claim this citation supports.")
    document_id: UUID | None = None
    version_id: UUID | None = None
    section: str = ""
    page_number: int | None = None
    evidence_spans: list[EvidenceSpanResponse] = Field(default_factory=list)


class RetrievalCandidateResponse(BaseModel):
    """
    A single chunk returned by the retrieval pipeline.

    Includes both the content and its scoring/metadata for transparency.
    """

    model_config = ConfigDict(frozen=True)

    chunk_id: UUID
    document_id: UUID
    version_id: UUID
    content: str
    section: str = ""
    page_number: int | None = None
    source: str = ""
    version_number: int = 1
    dense_score: float = 0.0
    sparse_score: float = 0.0
    combined_score: float = 0.0
    rerank_score: float | None = None
    is_stale: bool = False
    valid_from: datetime | None = None
    valid_until: datetime | None = None


class ConflictGroupResponse(BaseModel):
    """
    A group of chunks that contain conflicting information.

    The generation layer uses these to surface disagreements transparently.
    """

    model_config = ConfigDict(frozen=True)

    conflict_id: UUID
    topic: str = Field(description="Brief description of the conflicting topic.")
    severity: ConflictSeverity
    candidates: list[RetrievalCandidateResponse] = Field(default_factory=list)
    explanation: str = Field(
        default="",
        description="Human-readable explanation of the conflict.",
    )


class RetrievalResult(BaseModel):
    """
    Complete output of the retrieval pipeline (before generation).

    This is a self-contained, serialisable object that can be consumed
    by the generation layer or returned directly for retrieval-only use.
    """

    model_config = ConfigDict(frozen=True)

    query: str
    classified_intent: QueryIntent
    candidates: list[RetrievalCandidateResponse] = Field(default_factory=list)
    conflicts: list[ConflictGroupResponse] = Field(default_factory=list)
    total_searched: int = 0
    retrieval_time_ms: float = 0.0
    rerank_time_ms: float = 0.0


class CitedAnswer(BaseModel):
    """
    The final grounded response with inline citations.

    This is the primary output of the full search-and-generate pipeline.
    Every factual claim in ``answer_text`` is linked to a ``Citation``
    via in-text markers like ``[1]``, ``[2]``.
    """

    model_config = ConfigDict(frozen=True)

    answer_text: str = Field(
        description="The LLM-generated response with inline citation markers.",
    )
    citations: list[CitationResponse] = Field(
        default_factory=list,
        description="Ordered list of citations referenced in the answer.",
    )
    conflicts_surfaced: list[ConflictGroupResponse] = Field(
        default_factory=list,
        description="Conflicts that were explicitly addressed in the answer.",
    )
    model_used: str = Field(
        default="",
        description="LLM model identifier used for generation.",
    )
    generation_time_ms: float = 0.0
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Model's self-assessed confidence in the answer.",
    )


class SearchResponse(BaseModel):
    """
    Top-level response for the ``POST /api/v1/search`` endpoint.

    Contains the retrieval results and, optionally, the generated answer.
    """

    model_config = ConfigDict(frozen=True)

    retrieval: RetrievalResult
    answer: CitedAnswer | None = Field(
        default=None,
        description="Present only when generate_answer=True in the request.",
    )
