"""
Domain models for Chunks and Chunk Metadata.

A Chunk is the atomic unit of knowledge in EKIS. Each chunk is a
semantically coherent text segment extracted from a document version,
enriched with structural and temporal metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID, uuid4

from ekis.config.constants import StalenessReason


@dataclass(frozen=True, slots=True)
class ChunkMetadata:
    """
    Structural and temporal metadata attached to every chunk.

    This metadata powers validity filtering, section-level retrieval,
    and supersession-aware search.

    Attributes:
        source:          Organisational origin of the parent document.
        document_type:   File format of the parent document.
        section:         Section heading or structural label (e.g. "3.2 Compliance").
        page_number:     Page number in the original document (None for TXT).
        valid_from:      Business-effective start date of the parent version.
        valid_until:     Business-effective end date (None = still valid).
        version_number:  Version of the parent document this chunk came from.
        tags:            Inherited tags from the parent document.
    """

    source: str = ""
    document_type: str = ""
    section: str = ""
    page_number: int | None = None
    valid_from: datetime = field(default_factory=datetime.now)
    valid_until: datetime | None = None
    version_number: int = 1
    tags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Chunk:
    """
    A semantically coherent text segment extracted from a document.

    Chunks are the primary unit indexed in the vector store. Each chunk
    carries enough metadata to support validity filtering, conflict
    detection, and citation linking without requiring a join back to
    the document table at retrieval time.

    Attributes:
        chunk_id:        Globally unique identifier for this chunk.
        document_id:     Parent document identifier.
        version_id:      Specific document version this chunk was extracted from.
        content:         The raw text content of the chunk.
        token_count:     Number of tokens in the chunk (model-specific).
        position:        Zero-based ordinal position within the document.
        metadata:        Structural and temporal metadata.
        is_stale:        Whether this chunk has been marked stale.
        staleness_reason: Why the chunk is stale (None if fresh).
        created_at:      When this chunk was created.
    """

    chunk_id: UUID = field(default_factory=uuid4)
    document_id: UUID = field(default_factory=uuid4)
    version_id: UUID = field(default_factory=uuid4)
    content: str = ""
    token_count: int = 0
    position: int = 0
    metadata: ChunkMetadata = field(default_factory=ChunkMetadata)
    is_stale: bool = False
    staleness_reason: StalenessReason | None = None
    created_at: datetime = field(default_factory=datetime.now)
