"""
Qdrant implementation of ``IVectorRepository``.

Wraps the ``AsyncQdrantClient`` and maps between EKIS internal types
and Qdrant's wire format. Supports named vectors (dense + sparse),
hybrid search with reciprocal rank fusion, payload filtering, and
collection lifecycle management.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any
from uuid import UUID

from qdrant_client import AsyncQdrantClient, models

from ekis.config.constants import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME
from ekis.config.settings import Settings
from ekis.repositories.interfaces.vector_repo import IVectorRepository
from ekis.schemas.internal.chunk import ChunkWithScore
from ekis.schemas.internal.embedding import EmbeddingResult, SparseVector

logger = logging.getLogger(__name__)


class QdrantVectorRepository(IVectorRepository):
    """
    Concrete ``IVectorRepository`` backed by Qdrant.

    Each instance holds a reference to the shared ``AsyncQdrantClient``
    and the target collection name. The client is created once during
    application startup and shared across all repository instances.
    """

    def __init__(
        self,
        client: AsyncQdrantClient,
        settings: Settings,
    ) -> None:
        self._client = client
        self._collection_name = settings.qdrant_collection_name
        self._dense_vector_size = settings.dense_vector_size

    # ── Payload helpers ─────────────────────────────────────────────

    @staticmethod
    def _serialize_payload(payload: dict[str, Any]) -> dict[str, Any]:
        """
        Ensure all payload values are Qdrant-compatible types.

        Converts UUIDs to strings and datetimes to ISO-8601 strings
        so they can be stored in Qdrant's payload index.
        """
        serialized: dict[str, Any] = {}
        for key, value in payload.items():
            if isinstance(value, UUID):
                serialized[key] = str(value)
            elif isinstance(value, datetime):
                serialized[key] = value.isoformat()
            elif isinstance(value, list):
                serialized[key] = [
                    str(v) if isinstance(v, UUID) else v for v in value
                ]
            else:
                serialized[key] = value
        return serialized

    @staticmethod
    def _scored_point_to_chunk(
        point: models.ScoredPoint,
        *,
        dense_score: float = 0.0,
        sparse_score: float = 0.0,
        combined_score: float = 0.0,
    ) -> ChunkWithScore:
        """
        Map a Qdrant ``ScoredPoint`` to an internal ``ChunkWithScore``.

        Extracts metadata from the point's payload and maps it to
        the typed schema fields.
        """
        payload = point.payload or {}

        valid_from = None
        if payload.get("valid_from"):
            try:
                valid_from = datetime.fromisoformat(payload["valid_from"])
            except (ValueError, TypeError):
                pass

        valid_until = None
        if payload.get("valid_until"):
            try:
                valid_until = datetime.fromisoformat(payload["valid_until"])
            except (ValueError, TypeError):
                pass

        return ChunkWithScore(
            chunk_id=UUID(str(point.id)),
            document_id=UUID(payload.get("document_id", "00000000-0000-0000-0000-000000000000")),
            version_id=UUID(payload.get("version_id", "00000000-0000-0000-0000-000000000000")),
            content=payload.get("content", ""),
            section=payload.get("section", ""),
            page_number=payload.get("page_number"),
            source=payload.get("source", ""),
            version_number=payload.get("version_number", 1),
            valid_from=valid_from,
            valid_until=valid_until,
            is_stale=payload.get("is_stale", False),
            dense_score=dense_score,
            sparse_score=sparse_score,
            combined_score=combined_score,
        )

    @staticmethod
    def _build_qdrant_filter(
        filters: dict[str, Any] | None,
    ) -> models.Filter | None:
        """
        Build a Qdrant ``Filter`` from a flat dict of conditions.

        Supports:
        - String equality: ``{"source": "HR"}``
        - List membership: ``{"document_id": ["uuid1", "uuid2"]}``
        - Boolean flags: ``{"is_stale": False}``
        """
        if not filters:
            return None

        must_conditions: list[models.Condition] = []

        for key, value in filters.items():
            if isinstance(value, list):
                must_conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchAny(any=value),
                    )
                )
            elif isinstance(value, bool):
                must_conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchValue(value=value),
                    )
                )
            elif isinstance(value, (str, int)):
                must_conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchValue(value=value),
                    )
                )

        if not must_conditions:
            return None

        return models.Filter(must=must_conditions)

    # ── Upsert ──────────────────────────────────────────────────────

    async def upsert_vectors(
        self,
        embeddings: list[EmbeddingResult],
        payloads: list[dict[str, Any]],
    ) -> None:
        if not embeddings:
            return

        points: list[models.PointStruct] = []
        for embedding, payload in zip(embeddings, payloads, strict=True):
            named_vectors: dict[str, Any] = {
                DENSE_VECTOR_NAME: embedding.dense_vector,
            }
            # Only include sparse vector if it has data
            if embedding.sparse_vector.indices:
                named_vectors[SPARSE_VECTOR_NAME] = models.SparseVector(
                    indices=embedding.sparse_vector.indices,
                    values=embedding.sparse_vector.values,
                )

            points.append(
                models.PointStruct(
                    id=str(embedding.chunk_id),
                    vector=named_vectors,
                    payload=self._serialize_payload(payload),
                )
            )

        # Upsert in batches of 100 to avoid oversized gRPC messages
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            await self._client.upsert(
                collection_name=self._collection_name,
                points=batch,
                wait=True,
            )
            logger.debug(
                "Upserted %d vector points (batch %d/%d)",
                len(batch),
                (i // batch_size) + 1,
                (len(points) + batch_size - 1) // batch_size,
            )

    # ── Search ──────────────────────────────────────────────────────

    async def hybrid_search(
        self,
        dense_vector: list[float],
        sparse_vector: SparseVector,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 20,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
    ) -> list[ChunkWithScore]:
        qdrant_filter = self._build_qdrant_filter(filters)

        # Use Qdrant's query API with prefetch for hybrid search
        # First, query dense and sparse separately, then combine via RRF
        prefetch = [
            models.Prefetch(
                query=dense_vector,
                using=DENSE_VECTOR_NAME,
                limit=top_k * 2,
                filter=qdrant_filter,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_vector.indices,
                    values=sparse_vector.values,
                ),
                using=SPARSE_VECTOR_NAME,
                limit=top_k * 2,
                filter=qdrant_filter,
            ),
        ]

        results = await self._client.query_points(
            collection_name=self._collection_name,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )

        chunks: list[ChunkWithScore] = []
        for point in results.points:
            chunks.append(
                self._scored_point_to_chunk(
                    point,
                    combined_score=point.score if point.score else 0.0,
                )
            )

        return chunks

    async def dense_search(
        self,
        dense_vector: list[float],
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 20,
    ) -> list[ChunkWithScore]:
        qdrant_filter = self._build_qdrant_filter(filters)

        results = await self._client.query_points(
            collection_name=self._collection_name,
            query=dense_vector,
            using=DENSE_VECTOR_NAME,
            limit=top_k,
            with_payload=True,
            query_filter=qdrant_filter,
        )

        chunks: list[ChunkWithScore] = []
        for point in results.points:
            score = point.score if point.score else 0.0
            chunks.append(
                self._scored_point_to_chunk(
                    point,
                    dense_score=score,
                    combined_score=score,
                )
            )

        return chunks

    # ── Delete ──────────────────────────────────────────────────────

    async def delete_vectors(self, chunk_ids: list[UUID]) -> None:
        if not chunk_ids:
            return

        await self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.PointIdsList(
                points=[str(cid) for cid in chunk_ids],
            ),
            wait=True,
        )

    async def delete_by_document(self, document_id: UUID) -> None:
        await self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=str(document_id)),
                        )
                    ]
                )
            ),
            wait=True,
        )

    # ── Update payload ──────────────────────────────────────────────

    async def update_payload(
        self,
        chunk_ids: list[UUID],
        payload_updates: dict[str, Any],
    ) -> None:
        if not chunk_ids:
            return

        serialized = self._serialize_payload(payload_updates)
        await self._client.set_payload(
            collection_name=self._collection_name,
            payload=serialized,
            points=[str(cid) for cid in chunk_ids],
            wait=True,
        )

    # ── Collection management ───────────────────────────────────────

    async def ensure_collection(self) -> None:
        collections = await self._client.get_collections()
        existing_names = [c.name for c in collections.collections]

        if self._collection_name in existing_names:
            logger.info(
                "Qdrant collection '%s' already exists, skipping creation.",
                self._collection_name,
            )
            return

        await self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=self._dense_vector_size,
                    distance=models.Distance.COSINE,
                ),
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                ),
            },
        )

        # Create payload indexes for filtered search
        for field_name in [
            "document_id",
            "version_id",
            "source",
            "document_type",
            "is_stale",
            "version_number",
        ]:
            await self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD
                if field_name not in ("version_number", "is_stale")
                else (
                    models.PayloadSchemaType.INTEGER
                    if field_name == "version_number"
                    else models.PayloadSchemaType.BOOL
                ),
            )

        logger.info(
            "Created Qdrant collection '%s' with dense(%d) + sparse vectors.",
            self._collection_name,
            self._dense_vector_size,
        )

    async def get_collection_info(self) -> dict[str, Any]:
        info = await self._client.get_collection(self._collection_name)
        return {
            "name": self._collection_name,
            "points_count": info.points_count,
            "vectors_count": info.indexed_vectors_count,
            "status": info.status.value if info.status else "unknown",
            "segments_count": info.segments_count,
            "config": {
                "dense_vector_size": self._dense_vector_size,
            },
        }
