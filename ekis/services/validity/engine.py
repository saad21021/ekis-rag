"""
Service interface for the Validity Engine.

Handles supersession detection, staleness filtering, temporal
validity constraints, and cross-version conflict detection.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from uuid import UUID

from ekis.schemas.internal.retrieval import (
    ConflictGroup,
    RetrievalCandidate,
    SupersessionStatus,
)


class IValidityEngine(ABC):
    """
    Contract for the validity and staleness subsystem.

    This engine is called during retrieval (post-search, pre-rerank)
    to filter out stale/superseded chunks and detect conflicts.
    """

    # ── Supersession ────────────────────────────────────────────────

    @abstractmethod
    async def check_supersession(
        self,
        document_id: UUID,
    ) -> SupersessionStatus:
        """
        Check the supersession status of a document.

        Traverses the supersession graph to determine whether the
        document has been superseded and identifies the current
        (latest) document in the chain.

        Args:
            document_id: The document to check.

        Returns:
            A ``SupersessionStatus`` with chain traversal results.
        """
        ...

    # ── Staleness filtering ─────────────────────────────────────────

    @abstractmethod
    async def filter_stale(
        self,
        candidates: list[RetrievalCandidate],
    ) -> list[RetrievalCandidate]:
        """
        Remove candidates that belong to superseded or stale documents.

        Args:
            candidates: Retrieval candidates from vector search.

        Returns:
            Filtered list with stale candidates removed.
        """
        ...

    # ── Temporal filtering ──────────────────────────────────────────

    @abstractmethod
    async def apply_valid_at_date(
        self,
        candidates: list[RetrievalCandidate],
        valid_at: datetime,
    ) -> list[RetrievalCandidate]:
        """
        Filter candidates to only those valid at a specific point in time.

        A candidate is valid at ``valid_at`` if:
        ``valid_from <= valid_at`` AND (``valid_until is None`` OR ``valid_until > valid_at``)

        Args:
            candidates: Retrieval candidates to filter.
            valid_at:   The point-in-time constraint.

        Returns:
            Candidates that were valid at the specified date.
        """
        ...

    # ── Conflict detection ──────────────────────────────────────────

    @abstractmethod
    async def detect_conflicts(
        self,
        candidates: list[RetrievalCandidate],
    ) -> list[ConflictGroup]:
        """
        Identify groups of candidates that contain conflicting
        information across different document versions.

        Conflict detection compares candidates from the same document
        lineage (different versions) or from different sources that
        address the same topic but disagree on facts.

        Args:
            candidates: Reranked retrieval candidates.

        Returns:
            A list of conflict groups. Empty if no conflicts detected.
        """
        ...
