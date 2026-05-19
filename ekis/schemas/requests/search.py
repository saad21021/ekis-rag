"""
Pydantic v2 request schemas for search / retrieval endpoints.

Defines the query payload and filter options sent by the client
when performing a knowledge search.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from ekis.config.constants import QueryIntent


class SearchFilters(BaseModel):
    """
    Optional filters applied to retrieval results.

    Filters are pushed down to the vector store as Qdrant ``Filter``
    conditions, and also used by the ``ValidityEngine`` for temporal
    and supersession-based filtering.
    """

    model_config = ConfigDict(strict=True, frozen=True)

    document_ids: list[UUID] | None = Field(
        default=None,
        description="Restrict search to specific documents.",
    )
    sources: list[str] | None = Field(
        default=None,
        description="Filter by organisational source (e.g. ['HR', 'Legal']).",
    )
    document_types: list[str] | None = Field(
        default=None,
        description="Filter by document format (e.g. ['pdf', 'docx']).",
    )
    tags: list[str] | None = Field(
        default=None,
        description="Filter by tags (AND semantics).",
    )
    valid_at_date: datetime | None = Field(
        default=None,
        description="Return only chunks valid at this point in time.",
    )
    exclude_stale: bool = Field(
        default=True,
        description="Whether to exclude superseded / stale chunks.",
    )
    min_version: int | None = Field(
        default=None,
        description="Minimum document version number to include.",
    )


class SearchQueryRequest(BaseModel):
    """
    The top-level search request body.

    Combines the natural-language query with optional retrieval
    configuration and filters.
    """

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        json_schema_extra={
            "examples": [
                {
                    "query": "What is the remote work policy for engineers?",
                    "top_k": 10,
                    "filters": {"sources": ["HR"], "exclude_stale": True},
                    "generate_answer": True,
                }
            ]
        },
    )

    query: str = Field(
        ...,
        min_length=1,
        max_length=2048,
        description="Natural-language search query.",
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of final results to return after reranking.",
    )
    intent_override: QueryIntent | None = Field(
        default=None,
        description="Force a specific retrieval strategy instead of auto-classification.",
    )
    filters: SearchFilters = Field(
        default_factory=SearchFilters,
        description="Optional metadata filters.",
    )
    generate_answer: bool = Field(
        default=True,
        description="Whether to invoke the LLM to produce a grounded answer.",
    )
    include_conflicts: bool = Field(
        default=True,
        description="Whether to detect and surface cross-version conflicts.",
    )
