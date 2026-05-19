"""
Internal schemas for embedding results.

Captures both dense and sparse vector representations of a chunk,
produced by the ``EmbeddingService`` and consumed by the vector
repository for upserting into Qdrant.
"""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class SparseVector(BaseModel):
    """
    A sparse vector representation (e.g. BM25 or SPLADE output).

    Stored as parallel lists of indices and values, matching Qdrant's
    sparse vector format.
    """

    model_config = ConfigDict(frozen=True)

    indices: list[int] = Field(default_factory=list)
    values: list[float] = Field(default_factory=list)


class EmbeddingResult(BaseModel):
    """
    Combined dense + sparse embedding for a single chunk.

    The ``EmbeddingService`` produces one of these per chunk. The vector
    repository consumes them for upsert into the Qdrant collection
    as named vectors.
    """

    model_config = ConfigDict(frozen=True)

    chunk_id: UUID
    dense_vector: list[float] = Field(default_factory=list)
    sparse_vector: SparseVector = Field(default_factory=SparseVector)
    model_name: str = Field(
        default="",
        description="Identifier of the dense embedding model used.",
    )
    dimensions: int = Field(
        default=0,
        description="Dimensionality of the dense vector.",
    )
