"""
Internal schemas for chunk data flowing between services.

These are NOT part of the API contract. They represent the internal
data shapes used within the retrieval and ingestion pipelines.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from ekis.config.constants import StalenessReason


class ChunkRecord(BaseModel):
    """
    Internal representation of a stored chunk with full metadata.

    Used by repositories and services — never exposed directly to clients.
    """

    model_config = ConfigDict(frozen=True)

    chunk_id: UUID
    document_id: UUID
    version_id: UUID
    content: str
    token_count: int = 0
    position: int = 0
    source: str = ""
    document_type: str = ""
    section: str = ""
    page_number: int | None = None
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    version_number: int = 1
    tags: list[str] = Field(default_factory=list)
    is_stale: bool = False
    staleness_reason: StalenessReason | None = None
    created_at: datetime = Field(default_factory=datetime.now)


class ChunkWithScore(BaseModel):
    """
    A chunk paired with retrieval scores from the vector store.

    Produced by ``IVectorRepository.hybrid_search()`` and consumed
    by the reranker and validity engine.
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
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    is_stale: bool = False
    dense_score: float = 0.0
    sparse_score: float = 0.0
    combined_score: float = 0.0
