"""
PostgreSQL implementation of ``IDocumentRepository``.

All database access is encapsulated here. This module maps between
SQLAlchemy ORM models and domain models, ensuring services never
see ORM internals.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ekis.config.constants import DocumentStatus
from ekis.core.exceptions import DocumentNotFoundError, DuplicateDocumentError
from ekis.db.models import DocumentModel, DocumentVersionModel
from ekis.domain.document import Document, DocumentVersion
from ekis.repositories.interfaces.document_repo import IDocumentRepository


class PostgresDocumentRepository(IDocumentRepository):
    """
    Concrete ``IDocumentRepository`` backed by PostgreSQL via async SQLAlchemy.

    Each instance is scoped to a single ``AsyncSession``, which is
    managed by the caller (typically the session dependency).
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    # ── Mapping helpers ─────────────────────────────────────────────

    @staticmethod
    def _version_to_domain(model: DocumentVersionModel) -> DocumentVersion:
        """Map an ORM version model to a domain ``DocumentVersion``."""
        return DocumentVersion(
            version_id=model.version_id,
            document_id=model.document_id,
            version_number=model.version_number,
            created_at=model.created_at,
            valid_from=model.valid_from,
            valid_until=model.valid_until,
            source_hash=model.source_hash,
            chunk_count=model.chunk_count,
        )

    @staticmethod
    def _document_to_domain(model: DocumentModel) -> Document:
        """Map an ORM document model (with versions) to a domain ``Document``."""
        return Document(
            document_id=model.document_id,
            filename=model.filename,
            document_type=model.document_type,  # type: ignore[arg-type]
            source=model.source,
            status=model.status,  # type: ignore[arg-type]
            uploaded_at=model.uploaded_at,
            superseded_by=model.superseded_by,
            versions=[
                PostgresDocumentRepository._version_to_domain(v)
                for v in model.versions
            ],
            tags=list(model.tags) if model.tags else [],
        )

    @staticmethod
    def _domain_to_orm(document: Document) -> DocumentModel:
        """Map a domain ``Document`` to an ORM model for insertion."""
        orm_doc = DocumentModel(
            document_id=document.document_id,
            filename=document.filename,
            document_type=document.document_type.value,
            source=document.source,
            status=document.status.value,
            uploaded_at=document.uploaded_at,
            superseded_by=document.superseded_by,
            tags=list(document.tags),
        )
        for version in document.versions:
            orm_doc.versions.append(
                DocumentVersionModel(
                    version_id=version.version_id,
                    document_id=document.document_id,
                    version_number=version.version_number,
                    created_at=version.created_at,
                    valid_from=version.valid_from,
                    valid_until=version.valid_until,
                    source_hash=version.source_hash,
                    chunk_count=version.chunk_count,
                )
            )
        return orm_doc

    # ── Create ──────────────────────────────────────────────────────

    async def create_document(self, document: Document) -> Document:
        # Check for existing document with same ID
        existing = await self._session.get(DocumentModel, document.document_id)
        if existing is not None:
            raise DuplicateDocumentError(
                source_hash=document.versions[0].source_hash if document.versions else "",
                existing_document_id=existing.document_id,
            )

        orm_doc = self._domain_to_orm(document)
        self._session.add(orm_doc)
        await self._session.flush()
        await self._session.refresh(orm_doc)
        return self._document_to_domain(orm_doc)

    async def add_version(
        self,
        document_id: UUID,
        version: DocumentVersion,
    ) -> DocumentVersion:
        doc = await self._session.get(DocumentModel, document_id)
        if doc is None:
            raise DocumentNotFoundError(document_id)

        orm_version = DocumentVersionModel(
            version_id=version.version_id,
            document_id=document_id,
            version_number=version.version_number,
            created_at=version.created_at,
            valid_from=version.valid_from,
            valid_until=version.valid_until,
            source_hash=version.source_hash,
            chunk_count=version.chunk_count,
        )
        self._session.add(orm_version)
        await self._session.flush()
        await self._session.refresh(orm_version)
        return self._version_to_domain(orm_version)

    # ── Read ────────────────────────────────────────────────────────

    async def get_document(self, document_id: UUID) -> Document | None:
        model = await self._session.get(DocumentModel, document_id)
        if model is None:
            return None
        return self._document_to_domain(model)

    async def get_version_history(
        self,
        document_id: UUID,
    ) -> list[DocumentVersion]:
        stmt = (
            select(DocumentVersionModel)
            .where(DocumentVersionModel.document_id == document_id)
            .order_by(DocumentVersionModel.version_number.asc())
        )
        result = await self._session.execute(stmt)
        rows = result.scalars().all()
        return [self._version_to_domain(r) for r in rows]

    async def list_documents(
        self,
        *,
        source: str | None = None,
        status: str | None = None,
        document_type: str | None = None,
        tags: list[str] | None = None,
        uploaded_after: datetime | None = None,
        uploaded_before: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Document]:
        stmt = select(DocumentModel)

        if source is not None:
            stmt = stmt.where(DocumentModel.source == source)
        if status is not None:
            stmt = stmt.where(DocumentModel.status == status)
        if document_type is not None:
            stmt = stmt.where(DocumentModel.document_type == document_type)
        if tags:
            # ARRAY contains — all specified tags must be present
            stmt = stmt.where(DocumentModel.tags.contains(tags))
        if uploaded_after is not None:
            stmt = stmt.where(DocumentModel.uploaded_at >= uploaded_after)
        if uploaded_before is not None:
            stmt = stmt.where(DocumentModel.uploaded_at <= uploaded_before)

        stmt = (
            stmt.order_by(DocumentModel.uploaded_at.desc())
            .limit(limit)
            .offset(offset)
        )

        result = await self._session.execute(stmt)
        rows = result.scalars().unique().all()
        return [self._document_to_domain(r) for r in rows]

    async def get_document_by_hash(self, source_hash: str) -> Document | None:
        stmt = (
            select(DocumentModel)
            .join(DocumentVersionModel)
            .where(DocumentVersionModel.source_hash == source_hash)
            .order_by(DocumentVersionModel.created_at.desc())
            .limit(1)
        )
        result = await self._session.execute(stmt)
        model = result.scalars().first()
        if model is None:
            return None
        return self._document_to_domain(model)

    # ── Update ──────────────────────────────────────────────────────

    async def mark_superseded(
        self,
        old_document_id: UUID,
        new_document_id: UUID,
    ) -> None:
        old_doc = await self._session.get(DocumentModel, old_document_id)
        if old_doc is None:
            raise DocumentNotFoundError(old_document_id)

        new_doc = await self._session.get(DocumentModel, new_document_id)
        if new_doc is None:
            raise DocumentNotFoundError(new_document_id)

        stmt = (
            update(DocumentModel)
            .where(DocumentModel.document_id == old_document_id)
            .values(
                status=DocumentStatus.SUPERSEDED.value,
                superseded_by=new_document_id,
            )
        )
        await self._session.execute(stmt)
        await self._session.flush()

    async def update_status(
        self,
        document_id: UUID,
        status: str,
    ) -> None:
        doc = await self._session.get(DocumentModel, document_id)
        if doc is None:
            raise DocumentNotFoundError(document_id)

        stmt = (
            update(DocumentModel)
            .where(DocumentModel.document_id == document_id)
            .values(status=status)
        )
        await self._session.execute(stmt)
        await self._session.flush()

    # ── Delete ──────────────────────────────────────────────────────

    async def delete_document(self, document_id: UUID) -> None:
        doc = await self._session.get(DocumentModel, document_id)
        if doc is None:
            raise DocumentNotFoundError(document_id)

        await self._session.delete(doc)
        await self._session.flush()

    # ── Supersession graph ──────────────────────────────────────────

    async def get_supersession_chain(
        self,
        document_id: UUID,
    ) -> list[UUID]:
        chain: list[UUID] = []
        current_id: UUID | None = document_id

        # Walk backwards to find the oldest ancestor
        visited: set[UUID] = set()
        ancestors: list[UUID] = []

        backward_id: UUID | None = document_id
        while backward_id is not None and backward_id not in visited:
            visited.add(backward_id)
            ancestors.insert(0, backward_id)
            # Find who this document superseded (reverse lookup)
            stmt = (
                select(DocumentModel.document_id)
                .where(DocumentModel.superseded_by == backward_id)
            )
            result = await self._session.execute(stmt)
            predecessor = result.scalar_one_or_none()
            backward_id = predecessor

        # Walk forward from the given document
        visited_forward: set[UUID] = set()
        forward_id: UUID | None = document_id
        successors: list[UUID] = []

        while forward_id is not None and forward_id not in visited_forward:
            visited_forward.add(forward_id)
            doc = await self._session.get(DocumentModel, forward_id)
            if doc is None:
                break
            if forward_id != document_id:
                successors.append(forward_id)
            forward_id = doc.superseded_by

        # Combine: ancestors (excluding document_id) + document_id + successors
        chain = ancestors + successors
        # Deduplicate while preserving order
        seen: set[UUID] = set()
        deduped: list[UUID] = []
        for uid in chain:
            if uid not in seen:
                seen.add(uid)
                deduped.append(uid)

        return deduped

    async def get_current_document(
        self,
        document_id: UUID,
    ) -> UUID | None:
        current_id: UUID | None = document_id
        visited: set[UUID] = set()

        while current_id is not None and current_id not in visited:
            visited.add(current_id)
            doc = await self._session.get(DocumentModel, current_id)
            if doc is None:
                return None
            if doc.superseded_by is None:
                return current_id
            current_id = doc.superseded_by

        return current_id
