"""
Internal schemas for retrieval pipeline data.

These models flow between the retrieval orchestrator, validity engine,
reranker, and conflict detector. They carry scoring and validity
information that is richer than what the API response exposes.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from ekis.config.constants import ConflictSeverity, StalenessReason


class RetrievalCandidate(BaseModel):
    """
    A chunk that has survived initial vector search and is a candidate
    for reranking.

    This is the primary data carrier within the retrieval pipeline.
    It accumulates scores as it passes through each stage.
    """

    model_config = ConfigDict(frozen=True)

    chunk_id: UUID
    document_id: UUID
    version_id: UUID
    content: str
    token_count: int = 0
    position: int = 0
    section: str = ""
    page_number: int | None = None
    source: str = ""
    document_type: str = ""
    version_number: int = 1
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    tags: list[str] = Field(default_factory=list)

    # ── Scoring fields (accumulated through the pipeline) ──
    dense_score: float = 0.0
    sparse_score: float = 0.0
    combined_score: float = 0.0
    rerank_score: float | None = None

    # ── Validity fields ──
    is_stale: bool = False
    staleness_reason: StalenessReason | None = None
    superseded_by: UUID | None = None


class RerankedResult(BaseModel):
    """
    A retrieval candidate after cross-encoder reranking.

    The ``rerank_score`` is now populated and the ``final_rank``
    reflects the reranker's ordering.
    """

    model_config = ConfigDict(frozen=True)

    candidate: RetrievalCandidate
    rerank_score: float
    final_rank: int


class ConflictGroup(BaseModel):
    """
    A group of retrieval candidates that contain conflicting information
    on the same topic across different document versions.

    The ``ConflictDetector`` produces these; the ``GenerationOrchestrator``
    consumes them to instruct the LLM to present both sides.

    Attributes:
        conflict_id:  Unique identifier for this conflict group.
        topic:        Brief description of the contested topic.
        severity:     How material the disagreement is.
        candidates:   The conflicting chunks (minimum 2).
        explanation:  Auto-generated or human explanation of the conflict.
    """

    model_config = ConfigDict(frozen=True)

    conflict_id: UUID = Field(default_factory=uuid4)
    topic: str = ""
    severity: ConflictSeverity = ConflictSeverity.MEDIUM
    candidates: list[RetrievalCandidate] = Field(default_factory=list)
    explanation: str = ""


class SupersessionStatus(BaseModel):
    """
    Result of checking a document's supersession state.

    Returned by ``ValidityEngine.check_supersession()``.
    """

    model_config = ConfigDict(frozen=True)

    document_id: UUID
    is_superseded: bool = False
    superseded_by: UUID | None = None
    supersession_chain: list[UUID] = Field(
        default_factory=list,
        description="Ordered chain: [oldest_doc, ..., newest_doc].",
    )
    current_document_id: UUID | None = Field(
        default=None,
        description="The latest non-superseded document in the chain.",
    )
