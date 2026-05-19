"""
Service interface for the Ingestion Orchestrator.

The orchestrator coordinates the full ingestion pipeline:
parse → chunk → enrich → embed → store. It is the single entry
point that route handlers call for document ingestion.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from uuid import UUID

from ekis.schemas.responses.document import IngestionResult


class IIngestionOrchestrator(ABC):
    """
    Contract for the document ingestion pipeline coordinator.

    Implementations must:
    - Accept raw file bytes and metadata
    - Parse, chunk, enrich, embed, and store atomically
    - Return a detailed ``IngestionResult`` with processing stats
    """

    @abstractmethod
    async def ingest(
        self,
        *,
        file_content: bytes,
        filename: str,
        source: str,
        tags: list[str] | None = None,
        valid_from: str | None = None,
        valid_until: str | None = None,
    ) -> IngestionResult:
        """
        Ingest a new document from raw file bytes.

        Pipeline steps:
        1. Hash the file for deduplication
        2. Parse raw content via ``DocumentParser``
        3. Chunk via ``SemanticChunker``
        4. Enrich metadata via ``MetadataEnricher``
        5. Generate embeddings via ``EmbeddingService``
        6. Store chunks in Postgres and vectors in Qdrant (parallel)
        7. Create document + version records in Postgres

        Args:
            file_content: Raw bytes of the uploaded file.
            filename:     Original filename (used for type detection).
            source:       Organisational origin.
            tags:         Optional categorical labels.
            valid_from:   ISO-8601 business-effective start date.
            valid_until:  ISO-8601 business-effective end date.

        Returns:
            Detailed ingestion result with stats and status.

        Raises:
            UnsupportedDocumentTypeError: If the file format is not supported.
            DuplicateDocumentError:       If an identical file hash exists.
            IngestionError:               If any pipeline step fails.
        """
        ...

    @abstractmethod
    async def re_ingest(self, document_id: UUID) -> IngestionResult:
        """
        Re-ingest an existing document, creating a new version.

        This re-runs the full pipeline on the original file content,
        which is useful when chunking or embedding strategies change.

        Args:
            document_id: The document to re-ingest.

        Returns:
            Ingestion result for the new version.

        Raises:
            DocumentNotFoundError: If the document does not exist.
        """
        ...
