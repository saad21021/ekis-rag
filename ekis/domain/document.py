"""
Domain models for Documents and Document Versions.

These are pure domain objects — no ORM, no framework dependencies.
They represent the core business entities of the document registry,
including version tracking and supersession relationships.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID, uuid4

from ekis.config.constants import DocumentStatus, DocumentType


@dataclass(frozen=True, slots=True)
class DocumentVersion:
    """
    An immutable snapshot of a document at a specific point in time.

    Each time a document is re-ingested or explicitly versioned, a new
    ``DocumentVersion`` is created. The ``version_number`` is monotonically
    increasing within a document lineage.

    Attributes:
        version_id:     Globally unique identifier for this version.
        document_id:    The parent document this version belongs to.
        version_number: Monotonically increasing integer within a document.
        created_at:     When this version was ingested.
        valid_from:     Business-effective start date (may differ from created_at).
        valid_until:    Business-effective end date (None = still valid).
        source_hash:    SHA-256 of the raw uploaded file for deduplication.
        chunk_count:    Number of chunks produced from this version.
    """

    version_id: UUID = field(default_factory=uuid4)
    document_id: UUID = field(default_factory=uuid4)
    version_number: int = 1
    created_at: datetime = field(default_factory=datetime.now)
    valid_from: datetime = field(default_factory=datetime.now)
    valid_until: datetime | None = None
    source_hash: str = ""
    chunk_count: int = 0


@dataclass(slots=True)
class Document:
    """
    Top-level document entity in the knowledge registry.

    A ``Document`` is the logical container for one or more ``DocumentVersion``
    records. It carries identity metadata that is stable across versions
    (filename, document type, source) and a mutable status that reflects
    its current lifecycle stage.

    Attributes:
        document_id:      Stable identifier across all versions of this document.
        filename:         Original upload filename.
        document_type:    File format enum (PDF, DOCX, TXT).
        source:           Organisational origin (e.g. "HR", "Legal", "Engineering").
        status:           Current lifecycle status.
        uploaded_at:      Timestamp of the initial upload.
        superseded_by:    If superseded, the ID of the replacing document.
        versions:         Ordered list of all versions (newest last).
        tags:             Free-form labels for categorical filtering.
    """

    document_id: UUID = field(default_factory=uuid4)
    filename: str = ""
    document_type: DocumentType = DocumentType.PDF
    source: str = ""
    status: DocumentStatus = DocumentStatus.PROCESSING
    uploaded_at: datetime = field(default_factory=datetime.now)
    superseded_by: UUID | None = None
    versions: list[DocumentVersion] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    @property
    def is_superseded(self) -> bool:
        """Whether this document has been replaced by a newer one."""
        return self.superseded_by is not None

    @property
    def current_version(self) -> DocumentVersion | None:
        """The most recent version, or None if no versions exist."""
        return self.versions[-1] if self.versions else None

    @property
    def current_version_number(self) -> int:
        """The highest version number, or 0 if no versions exist."""
        return self.versions[-1].version_number if self.versions else 0
