"""
Domain-specific exception hierarchy for EKIS.

All exceptions inherit from ``EKISBaseException`` so that the global
error-handler middleware can catch and map them to HTTP status codes
in a single place. Business logic raises these; routes never do.
"""

from __future__ import annotations

from uuid import UUID


class EKISBaseException(Exception):
    """Root exception for all EKIS domain errors."""

    def __init__(self, message: str = "", *, detail: str = "") -> None:
        self.message = message
        self.detail = detail
        super().__init__(message)


# ── Document errors ─────────────────────────────────────────────────


class DocumentNotFoundError(EKISBaseException):
    """Raised when a document ID does not exist in the registry."""

    def __init__(self, document_id: UUID) -> None:
        self.document_id = document_id
        super().__init__(
            message=f"Document not found: {document_id}",
            detail=str(document_id),
        )


class DuplicateDocumentError(EKISBaseException):
    """Raised when a document with the same hash already exists."""

    def __init__(self, source_hash: str, existing_document_id: UUID) -> None:
        self.source_hash = source_hash
        self.existing_document_id = existing_document_id
        super().__init__(
            message=f"Duplicate document (hash={source_hash[:12]}…, existing={existing_document_id})",
            detail=source_hash,
        )


class UnsupportedDocumentTypeError(EKISBaseException):
    """Raised when the uploaded file format is not supported."""

    def __init__(self, filename: str) -> None:
        self.filename = filename
        super().__init__(
            message=f"Unsupported document type: {filename}",
            detail=filename,
        )


class StaleDocumentError(EKISBaseException):
    """Raised when an operation targets a stale/superseded document."""

    def __init__(self, document_id: UUID, superseded_by: UUID) -> None:
        self.document_id = document_id
        self.superseded_by = superseded_by
        super().__init__(
            message=f"Document {document_id} is superseded by {superseded_by}",
        )


# ── Ingestion errors ────────────────────────────────────────────────


class IngestionError(EKISBaseException):
    """Raised when the ingestion pipeline fails at any stage."""

    def __init__(self, stage: str, message: str = "") -> None:
        self.stage = stage
        super().__init__(
            message=f"Ingestion failed at stage '{stage}': {message}",
            detail=stage,
        )


class ParseError(IngestionError):
    """Raised when document parsing fails."""

    def __init__(self, message: str = "") -> None:
        super().__init__(stage="parsing", message=message)


class ChunkingError(IngestionError):
    """Raised when semantic chunking fails."""

    def __init__(self, message: str = "") -> None:
        super().__init__(stage="chunking", message=message)


class EmbeddingError(IngestionError):
    """Raised when embedding generation fails."""

    def __init__(self, message: str = "") -> None:
        super().__init__(stage="embedding", message=message)


# ── Retrieval errors ────────────────────────────────────────────────


class RetrievalError(EKISBaseException):
    """Raised when the retrieval pipeline encounters a failure."""

    pass


class VectorSearchError(RetrievalError):
    """Raised when the vector store search fails."""

    pass


class RerankError(RetrievalError):
    """Raised when the reranking service fails."""

    pass


# ── Generation errors ───────────────────────────────────────────────


class GenerationError(EKISBaseException):
    """Raised when grounded generation fails."""

    pass


class EmptyEvidenceError(GenerationError):
    """Raised when generation is attempted with no evidence."""

    def __init__(self) -> None:
        super().__init__(message="Cannot generate answer with empty evidence set")


class LLMError(GenerationError):
    """Base error for LLM provider failures."""

    pass


class LLMConnectionError(LLMError):
    """Raised when the LLM provider is unreachable."""

    pass


class LLMRateLimitError(LLMError):
    """Raised when the LLM provider rate-limits the request."""

    def __init__(self, retry_after_seconds: float | None = None) -> None:
        self.retry_after_seconds = retry_after_seconds
        super().__init__(
            message=f"LLM rate limited (retry after {retry_after_seconds}s)"
            if retry_after_seconds
            else "LLM rate limited",
        )


# ── Chunk errors ────────────────────────────────────────────────────


class DuplicateChunkError(EKISBaseException):
    """Raised when a chunk with the same ID already exists."""

    def __init__(self, chunk_id: UUID) -> None:
        self.chunk_id = chunk_id
        super().__init__(
            message=f"Duplicate chunk: {chunk_id}",
            detail=str(chunk_id),
        )
