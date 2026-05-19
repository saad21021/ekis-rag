"""
Abstract repository interface for Document persistence.

Defines the contract that any document storage backend (Postgres,
DynamoDB, etc.) must fulfil. Services depend on this ABC, never on
concrete implementations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from uuid import UUID

from ekis.domain.document import Document, DocumentVersion


class IDocumentRepository(ABC):
    """
    Persistence contract for ``Document`` and ``DocumentVersion`` entities.

    All methods are async to support non-blocking I/O with the underlying
    storage engine (e.g. async SQLAlchemy + asyncpg).
    """

    # ── Create ──────────────────────────────────────────────────────

    @abstractmethod
    async def create_document(self, document: Document) -> Document:
        """
        Persist a new document and its initial version.

        Args:
            document: The document entity to create. Must have at least
                      one entry in ``document.versions``.

        Returns:
            The persisted document with any server-generated fields populated.

        Raises:
            DuplicateDocumentError: If a document with the same ``document_id``
                                   already exists.
        """
        ...

    @abstractmethod
    async def add_version(
        self,
        document_id: UUID,
        version: DocumentVersion,
    ) -> DocumentVersion:
        """
        Append a new version to an existing document.

        Args:
            document_id: The parent document's identifier.
            version:     The new version to add.

        Returns:
            The persisted version with server-generated fields populated.

        Raises:
            DocumentNotFoundError: If no document with ``document_id`` exists.
        """
        ...

    # ── Read ────────────────────────────────────────────────────────

    @abstractmethod
    async def get_document(self, document_id: UUID) -> Document | None:
        """
        Retrieve a document by its identifier, including all versions.

        Returns:
            The document, or ``None`` if not found.
        """
        ...

    @abstractmethod
    async def get_version_history(
        self,
        document_id: UUID,
    ) -> list[DocumentVersion]:
        """
        Retrieve the full version history for a document, ordered by
        ``version_number`` ascending.
        """
        ...

    @abstractmethod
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
        """
        List documents with optional filters and pagination.
        """
        ...

    @abstractmethod
    async def get_document_by_hash(self, source_hash: str) -> Document | None:
        """
        Find a document whose latest version matches the given file hash.

        Used for deduplication during ingestion.
        """
        ...

    # ── Update ──────────────────────────────────────────────────────

    @abstractmethod
    async def mark_superseded(
        self,
        old_document_id: UUID,
        new_document_id: UUID,
    ) -> None:
        """
        Mark ``old_document_id`` as superseded by ``new_document_id``.

        This sets ``status = SUPERSEDED`` and ``superseded_by = new_document_id``
        on the old document.

        Raises:
            DocumentNotFoundError: If either document does not exist.
        """
        ...

    @abstractmethod
    async def update_status(
        self,
        document_id: UUID,
        status: str,
    ) -> None:
        """
        Update the lifecycle status of a document.
        """
        ...

    # ── Delete ──────────────────────────────────────────────────────

    @abstractmethod
    async def delete_document(self, document_id: UUID) -> None:
        """
        Hard-delete a document and all its versions.

        This is destructive and should only be used for GDPR/compliance
        erasure requests. Normal removal should use ``update_status(ARCHIVED)``.
        """
        ...

    # ── Supersession graph ──────────────────────────────────────────

    @abstractmethod
    async def get_supersession_chain(
        self,
        document_id: UUID,
    ) -> list[UUID]:
        """
        Traverse the supersession graph starting from ``document_id``
        and return the ordered chain ``[oldest, ..., newest]``.
        """
        ...

    @abstractmethod
    async def get_current_document(
        self,
        document_id: UUID,
    ) -> UUID | None:
        """
        Follow the supersession chain from ``document_id`` to find
        the latest non-superseded document.

        Returns:
            The ``document_id`` of the current document, or ``None``
            if ``document_id`` itself does not exist.
        """
        ...
