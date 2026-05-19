"""
Service interface for the Metadata Enricher.

Takes raw chunks and enriches them with document-level and
section-level metadata (source, version, dates, tags).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from uuid import UUID

from ekis.domain.chunk import Chunk
from ekis.domain.document import Document
from ekis.services.ingestion.chunker import RawChunk


class IMetadataEnricher(ABC):
    """
    Contract for chunk metadata enrichment.

    Implementations take raw chunks (text + position) and combine
    them with document-level metadata to produce fully enriched
    ``Chunk`` domain objects ready for embedding and storage.
    """

    @abstractmethod
    async def enrich(
        self,
        raw_chunks: list[RawChunk],
        document: Document,
        version_id: UUID,
    ) -> list[Chunk]:
        """
        Enrich raw chunks with document and version metadata.

        For each ``RawChunk``, this produces a ``Chunk`` with a populated
        ``ChunkMetadata`` containing source, document type, section,
        valid_from/valid_until, version number, and tags.

        Args:
            raw_chunks:  Output of ``ISemanticChunker.chunk()``.
            document:    The parent document entity.
            version_id:  The specific version these chunks belong to.

        Returns:
            Fully enriched ``Chunk`` domain objects.
        """
        ...
