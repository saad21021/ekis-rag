"""
Domain models for citations and evidence spans.

These models represent the link between a generated claim and the
retrieved evidence that supports it. They are the backbone of
EKIS's citation-constrained, grounded generation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID, uuid4


@dataclass(frozen=True, slots=True)
class EvidenceSpan:
    """
    A contiguous span of text within a chunk that directly supports a claim.

    When the ``CitationLinker`` maps a generated ``[N]`` marker back to
    its source, it identifies the exact substring in the chunk that was
    used as evidence.

    Attributes:
        chunk_id:    The chunk this span belongs to.
        text:        The exact supporting text extracted from the chunk.
        start_char:  Character offset of the span start within the chunk.
        end_char:    Character offset of the span end within the chunk.
        relevance:   Relevance score assigned by the reranker (0.0–1.0).
    """

    chunk_id: UUID
    text: str
    start_char: int = 0
    end_char: int = 0
    relevance: float = 0.0


@dataclass(frozen=True, slots=True)
class Citation:
    """
    A single citation linking a generated claim to one or more evidence spans.

    Each ``[N]`` marker in the generated response maps to exactly one
    ``Citation`` object. A citation may reference multiple evidence spans
    if the claim is supported by converging evidence from different chunks.

    Attributes:
        citation_id:    Unique identifier for this citation.
        marker:         The in-text marker (e.g. "[1]", "[2]").
        claim_text:     The sentence or clause in the generated response.
        evidence_spans: The supporting evidence from retrieved chunks.
        document_id:    Primary document the evidence comes from.
        version_id:     Specific version of the document.
        section:        Section heading in the source document.
        page_number:    Page number in the source document (None for TXT).
    """

    citation_id: UUID = field(default_factory=uuid4)
    marker: str = ""
    claim_text: str = ""
    evidence_spans: tuple[EvidenceSpan, ...] = ()
    document_id: UUID | None = None
    version_id: UUID | None = None
    section: str = ""
    page_number: int | None = None
