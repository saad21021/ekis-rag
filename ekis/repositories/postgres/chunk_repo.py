"""
PostgreSQL implementation of ``IChunkRepository``.

Handles chunk metadata persistence, staleness management, and
bulk operations. Vector embeddings are NOT stored here — they
live in Qdrant via ``IVectorRepository``.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ekis.config.constants import StalenessReason
from ekis.db.models import ChunkModel
from ekis.repositories.interfaces.chunk_repo import IChunkRepository
from ekis.schemas.internal.chunk import ChunkRecord


class PostgresChunkRepository(IChunkRepository):
    """
    Concrete ``IChunkRepository`` backed by PostgreSQL via async SQLAlchemy.

    Each instance is scoped to a single ``AsyncSession``.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    # ── Mapping helpers ─────────────────────────────────────────────

    @staticmethod
    def _to_record(model: ChunkModel) -> ChunkRecord:
        """Map an ORM chunk model to an internal ``ChunkRecord`` schema."""
        return ChunkRecord(
            chunk_id=model.chunk_id,
            document_id=model.document_id,
            version_id=model.version_id,
            content=model.content,
            token_count=model.token_count,
            position=model.position,
            source=model.source,
            document_type=model.document_type,
            section=model.section,
            page_number=model.page_number,
            valid_from=model.valid_from,
            valid_until=model.valid_until,
            version_number=model.version_number,
            tags=list(model.tags) if model.tags else [],
            is_stale=model.is_stale,
            staleness_reason=model.staleness_reason,  # type: ignore[arg-type]
            created_at=model.created_at,
        )

    @staticmethod
    def _to_orm(record: ChunkRecord) -> ChunkModel:
        """Map a ``ChunkRecord`` to an ORM model for insertion."""
        return ChunkModel(
            chunk_id=record.chunk_id,
            document_id=record.document_id,
            version_id=record.version_id,
            content=record.content,
            token_count=record.token_count,
            position=record.position,
            source=record.source,
            document_type=record.document_type,
            section=record.section,
            page_number=record.page_number,
            valid_from=record.valid_from,
            valid_until=record.valid_until,
            version_number=record.version_number,
            tags=list(record.tags),
            is_stale=record.is_stale,
            staleness_reason=record.staleness_reason.value if record.staleness_reason else None,
            created_at=record.created_at,
        )

    # ── Create ──────────────────────────────────────────────────────

    async def store_chunks(self, chunks: list[ChunkRecord]) -> None:
        if not chunks:
            return

        orm_models = [self._to_orm(c) for c in chunks]
        self._session.add_all(orm_models)
        await self._session.flush()

    # ── Read ────────────────────────────────────────────────────────

    async def get_chunks_by_document(
        self,
        document_id: UUID,
        *,
        include_stale: bool = False,
    ) -> list[ChunkRecord]:
        stmt = (
            select(ChunkModel)
            .where(ChunkModel.document_id == document_id)
        )
        if not include_stale:
            stmt = stmt.where(ChunkModel.is_stale == False)  # noqa: E712

        stmt = stmt.order_by(ChunkModel.position.asc())

        result = await self._session.execute(stmt)
        rows = result.scalars().all()
        return [self._to_record(r) for r in rows]

    async def get_chunks_by_version(
        self,
        version_id: UUID,
    ) -> list[ChunkRecord]:
        stmt = (
            select(ChunkModel)
            .where(ChunkModel.version_id == version_id)
            .order_by(ChunkModel.position.asc())
        )
        result = await self._session.execute(stmt)
        rows = result.scalars().all()
        return [self._to_record(r) for r in rows]

    async def get_chunk(self, chunk_id: UUID) -> ChunkRecord | None:
        model = await self._session.get(ChunkModel, chunk_id)
        if model is None:
            return None
        return self._to_record(model)

    async def get_chunks_by_ids(
        self,
        chunk_ids: list[UUID],
    ) -> list[ChunkRecord]:
        if not chunk_ids:
            return []

        stmt = (
            select(ChunkModel)
            .where(ChunkModel.chunk_id.in_(chunk_ids))
        )
        result = await self._session.execute(stmt)
        rows = result.scalars().all()
        return [self._to_record(r) for r in rows]

    # ── Update ──────────────────────────────────────────────────────

    async def flag_stale(
        self,
        chunk_ids: list[UUID],
        reason: StalenessReason,
    ) -> int:
        if not chunk_ids:
            return 0

        stmt = (
            update(ChunkModel)
            .where(ChunkModel.chunk_id.in_(chunk_ids))
            .values(
                is_stale=True,
                staleness_reason=reason.value,
            )
        )
        result = await self._session.execute(stmt)
        await self._session.flush()
        return result.rowcount  # type: ignore[return-value]

    async def unflag_stale(self, chunk_ids: list[UUID]) -> int:
        if not chunk_ids:
            return 0

        stmt = (
            update(ChunkModel)
            .where(ChunkModel.chunk_id.in_(chunk_ids))
            .values(
                is_stale=False,
                staleness_reason=None,
            )
        )
        result = await self._session.execute(stmt)
        await self._session.flush()
        return result.rowcount  # type: ignore[return-value]

    # ── Delete ──────────────────────────────────────────────────────

    async def delete_by_document(self, document_id: UUID) -> int:
        stmt = (
            delete(ChunkModel)
            .where(ChunkModel.document_id == document_id)
        )
        result = await self._session.execute(stmt)
        await self._session.flush()
        return result.rowcount  # type: ignore[return-value]

    async def delete_by_version(self, version_id: UUID) -> int:
        stmt = (
            delete(ChunkModel)
            .where(ChunkModel.version_id == version_id)
        )
        result = await self._session.execute(stmt)
        await self._session.flush()
        return result.rowcount  # type: ignore[return-value]
