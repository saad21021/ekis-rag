"""
System-wide enumerations and constants for EKIS.

This module defines all shared enums, literal types, and magic values
used across the application. Centralising them here prevents stringly-typed
code and ensures a single source of truth for domain vocabulary.
"""

from enum import StrEnum, unique


# ────────────────────────────────────────────────────────────────────
# Document-related enums
# ────────────────────────────────────────────────────────────────────


@unique
class DocumentType(StrEnum):
    """Supported document formats for ingestion."""

    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"


@unique
class DocumentStatus(StrEnum):
    """Lifecycle status of a document in the registry."""

    ACTIVE = "active"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"
    PROCESSING = "processing"
    FAILED = "failed"


@unique
class IngestionStatus(StrEnum):
    """Progress status of a document ingestion job."""

    PENDING = "pending"
    PARSING = "parsing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    STORING = "storing"
    COMPLETED = "completed"
    FAILED = "failed"


# ────────────────────────────────────────────────────────────────────
# Retrieval-related enums
# ────────────────────────────────────────────────────────────────────


@unique
class QueryIntent(StrEnum):
    """Classified intent that determines retrieval strategy."""

    SEMANTIC = "semantic"
    HYBRID = "hybrid"


@unique
class RerankerProvider(StrEnum):
    """Supported reranking model providers."""

    COHERE = "cohere"
    BGE = "bge"


@unique
class SparseEncoderType(StrEnum):
    """Supported sparse encoding strategies."""

    BM25 = "bm25"
    SPLADE = "splade"


# ────────────────────────────────────────────────────────────────────
# LLM-related enums
# ────────────────────────────────────────────────────────────────────


@unique
class LLMProvider(StrEnum):
    """Supported large-language-model providers."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"


@unique
class LLMModel(StrEnum):
    """Known model identifiers for each provider."""

    CLAUDE_SONNET = "claude-sonnet-4-20250514"
    CLAUDE_HAIKU = "claude-haiku-4-20250414"
    GPT_4O = "gpt-4o"
    GPT_4O_MINI = "gpt-4o-mini"


# ────────────────────────────────────────────────────────────────────
# Conflict / validity enums
# ────────────────────────────────────────────────────────────────────


@unique
class ConflictSeverity(StrEnum):
    """How serious a cross-version conflict is."""

    LOW = "low"          # Minor wording differences
    MEDIUM = "medium"    # Material factual differences
    HIGH = "high"        # Contradictory directives or policy changes


@unique
class StalenessReason(StrEnum):
    """Why a chunk is considered stale."""

    SUPERSEDED = "superseded"
    EXPIRED = "expired"
    MANUALLY_FLAGGED = "manually_flagged"


# ────────────────────────────────────────────────────────────────────
# System-wide constants
# ────────────────────────────────────────────────────────────────────

DEFAULT_TOP_K: int = 20
"""Default number of candidates returned by vector search before reranking."""

RERANK_TOP_N: int = 10
"""Number of results kept after reranking."""

MAX_CHUNK_TOKENS: int = 512
"""Upper bound on chunk size in tokens (used by SemanticChunker)."""

MIN_CHUNK_TOKENS: int = 64
"""Lower bound on chunk size in tokens (used by SemanticChunker)."""

QDRANT_COLLECTION_NAME: str = "ekis_chunks"
"""Default Qdrant collection name."""

DENSE_VECTOR_NAME: str = "dense"
"""Named-vector key for dense embeddings in Qdrant."""

SPARSE_VECTOR_NAME: str = "sparse"
"""Named-vector key for sparse embeddings in Qdrant."""
