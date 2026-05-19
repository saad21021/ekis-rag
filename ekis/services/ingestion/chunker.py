"""
Service interface for the Semantic Chunker.

Splits parsed documents into semantically coherent chunks using
spaCy sentence boundaries and similarity thresholds.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ekis.services.ingestion.parser import ParsedDocument


@dataclass(frozen=True, slots=True)
class RawChunk:
    """
    A text chunk produced by the semantic chunker, before metadata
    enrichment and embedding.

    Attributes:
        content:     The text content of the chunk.
        token_count: Approximate token count.
        position:    Zero-based ordinal position within the document.
        page_number: Source page number (None for TXT).
        section:     Section heading this chunk belongs to.
    """

    content: str
    token_count: int = 0
    position: int = 0
    page_number: int | None = None
    section: str = ""


@dataclass(frozen=True, slots=True)
class ChunkingResult:
    """
    Output of the semantic chunking process.

    Attributes:
        chunks:       The produced chunks.
        total_tokens: Sum of all chunk token counts.
        strategy:     Description of the chunking strategy used.
    """

    chunks: list[RawChunk] = field(default_factory=list)
    total_tokens: int = 0
    strategy: str = "semantic_spacy"


class ISemanticChunker(ABC):
    """
    Contract for semantic chunking services.

    Implementations split a ``ParsedDocument`` into semantically coherent
    chunks, respecting sentence boundaries and configurable size limits.
    """

    @abstractmethod
    async def chunk(
        self,
        parsed_document: ParsedDocument,
        *,
        max_tokens: int = 512,
        min_tokens: int = 64,
        overlap_tokens: int = 0,
    ) -> ChunkingResult:
        """
        Split a parsed document into semantic chunks.

        Args:
            parsed_document: The output of ``IDocumentParser.parse()``.
            max_tokens:      Maximum tokens per chunk.
            min_tokens:      Minimum tokens per chunk (merge small segments).
            overlap_tokens:  Token overlap between adjacent chunks.

        Returns:
            A ``ChunkingResult`` with ordered chunks and statistics.
        """
        ...
