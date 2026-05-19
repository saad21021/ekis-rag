"""
SQLAlchemy 2.0 ORM models for EKIS.

These models define the relational schema for documents, versions,
and chunks in PostgreSQL. They use the modern ``Mapped`` / ``mapped_column``
declarative style introduced in SQLAlchemy 2.0.

These are infrastructure-layer objects — services never import them
directly. The repository implementations map between these ORM models
and the domain models / internal schemas that services consume.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, UUID as PG_UUID
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
)


class Base(DeclarativeBase):
    """Declarative base for all EKIS ORM models."""

    pass


class DocumentModel(Base):
    """
    ORM model for the ``documents`` table.

    Stores identity and lifecycle metadata for each document in
    the knowledge registry. Versions are stored in a separate table
    with a one-to-many relationship.
    """

    __tablename__ = "documents"

    document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    document_type: Mapped[str] = mapped_column(String(16), nullable=False)
    source: Mapped[str] = mapped_column(String(256), nullable=False, index=True)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="processing",
        index=True,
    )
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    superseded_by: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("documents.document_id", ondelete="SET NULL"),
        nullable=True,
        default=None,
    )
    tags: Mapped[list[str]] = mapped_column(
        ARRAY(String(128)),
        nullable=False,
        default=list,
    )

    # ── Relationships ───────────────────────────────────────────────

    versions: Mapped[list[DocumentVersionModel]] = relationship(
        "DocumentVersionModel",
        back_populates="document",
        order_by="DocumentVersionModel.version_number",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    # ── Table-level indexes ─────────────────────────────────────────

    __table_args__ = (
        Index("ix_documents_superseded_by", "superseded_by"),
        Index("ix_documents_uploaded_at", "uploaded_at"),
    )

    def __repr__(self) -> str:
        return (
            f"<DocumentModel(id={self.document_id}, "
            f"filename={self.filename!r}, status={self.status!r})>"
        )


class DocumentVersionModel(Base):
    """
    ORM model for the ``document_versions`` table.

    Each row is an immutable snapshot of a document at a specific
    point in time. The ``version_number`` is monotonically increasing
    within a document lineage.
    """

    __tablename__ = "document_versions"

    version_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )
    document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("documents.document_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    version_number: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=1,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    valid_from: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    valid_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        default=None,
    )
    source_hash: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        default="",
        index=True,
    )
    chunk_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    # ── Relationships ───────────────────────────────────────────────

    document: Mapped[DocumentModel] = relationship(
        "DocumentModel",
        back_populates="versions",
    )

    # ── Constraints ─────────────────────────────────────────────────

    __table_args__ = (
        Index(
            "uq_document_version_number",
            "document_id",
            "version_number",
            unique=True,
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<DocumentVersionModel(version_id={self.version_id}, "
            f"doc={self.document_id}, v{self.version_number})>"
        )


class ChunkModel(Base):
    """
    ORM model for the ``chunks`` table.

    Stores chunk metadata in PostgreSQL. The actual vector embeddings
    live in Qdrant. This table enables relational queries for
    staleness management, version-based bulk operations, and
    citation hydration.
    """

    __tablename__ = "chunks"

    chunk_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )
    document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("documents.document_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    version_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("document_versions.version_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # ── Denormalised metadata (avoids joins at retrieval time) ───────

    source: Mapped[str] = mapped_column(String(256), nullable=False, default="")
    document_type: Mapped[str] = mapped_column(String(16), nullable=False, default="")
    section: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    valid_from: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, default=None,
    )
    valid_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, default=None,
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    tags: Mapped[list[str]] = mapped_column(
        ARRAY(String(128)), nullable=False, default=list,
    )

    # ── Staleness fields ────────────────────────────────────────────

    is_stale: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, index=True,
    )
    staleness_reason: Mapped[str | None] = mapped_column(
        String(32), nullable=True, default=None,
    )

    # ── Timestamps ──────────────────────────────────────────────────

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    # ── Table-level indexes ─────────────────────────────────────────

    __table_args__ = (
        Index("ix_chunks_document_position", "document_id", "position"),
        Index("ix_chunks_version_id", "version_id"),
        Index("ix_chunks_stale", "is_stale"),
    )

    def __repr__(self) -> str:
        return (
            f"<ChunkModel(id={self.chunk_id}, "
            f"doc={self.document_id}, pos={self.position})>"
        )
