"""
Pydantic v2 response schemas for document endpoints.

These schemas define the shape of HTTP responses returned by document
ingestion, listing, and management endpoints.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from ekis.config.constants import DocumentStatus, DocumentType
from ekis.config.constants import IngestionStatus as IngestionStatusEnum


class DocumentVersionResponse(BaseModel):
    """Wire representation of a single document version."""

    model_config = ConfigDict(from_attributes=True, frozen=True)

    version_id: UUID
    version_number: int
    created_at: datetime
    valid_from: datetime
    valid_until: datetime | None = None
    source_hash: str
    chunk_count: int


class DocumentResponse(BaseModel):
    """Wire representation of a document with its version history."""

    model_config = ConfigDict(from_attributes=True, frozen=True)

    document_id: UUID
    filename: str
    document_type: DocumentType
    source: str
    status: DocumentStatus
    uploaded_at: datetime
    superseded_by: UUID | None = None
    tags: list[str] = Field(default_factory=list)
    versions: list[DocumentVersionResponse] = Field(default_factory=list)


class IngestionResult(BaseModel):
    """
    Result returned after a document ingestion job completes.

    Includes the document identity, version created, and processing
    statistics for observability.
    """

    model_config = ConfigDict(frozen=True)

    document_id: UUID
    version_id: UUID
    version_number: int
    status: IngestionStatusEnum
    filename: str
    document_type: DocumentType
    chunk_count: int = 0
    total_tokens: int = 0
    processing_time_ms: float = 0.0
    errors: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)
