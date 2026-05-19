"""
Service interface for the Document Parser.

Wraps the Unstructured library to extract raw text and structural
elements from PDF, DOCX, and TXT files.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ParsedElement:
    """
    A structural element extracted from a document.

    Attributes:
        text:        The text content of the element.
        element_type: Type label (e.g. 'Title', 'NarrativeText', 'ListItem').
        page_number: Page number in the source document (None for TXT).
        section:     Inferred section heading this element belongs to.
        metadata:    Additional Unstructured metadata.
    """

    text: str
    element_type: str = ""
    page_number: int | None = None
    section: str = ""
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """
    The complete parsed output of a document.

    Attributes:
        elements:   Ordered list of parsed structural elements.
        full_text:  Concatenated plain text of the entire document.
        page_count: Total number of pages (None for TXT).
        title:      Detected document title (if any).
    """

    elements: list[ParsedElement] = field(default_factory=list)
    full_text: str = ""
    page_count: int | None = None
    title: str = ""


class IDocumentParser(ABC):
    """
    Contract for document parsing services.

    Implementations wrap Unstructured (or alternative parsers) and
    produce ``ParsedDocument`` objects from raw file bytes.
    """

    @abstractmethod
    async def parse(
        self,
        file_content: bytes,
        filename: str,
    ) -> ParsedDocument:
        """
        Parse a document from raw file bytes.

        Args:
            file_content: Raw bytes of the file.
            filename:     Original filename (used for format detection).

        Returns:
            A structured representation of the document content.

        Raises:
            UnsupportedDocumentTypeError: If the format is not supported.
            ParseError: If the document cannot be parsed.
        """
        ...
