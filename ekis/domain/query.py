"""
Domain models for query classification.

These models capture how an incoming user query is analysed and
classified before being routed to the appropriate retrieval strategy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from ekis.config.constants import QueryIntent


@dataclass(frozen=True, slots=True)
class ClassifiedQuery:
    """
    A user query after classification and pre-processing.

    The ``QueryClassifier`` service produces this object, which the
    ``HybridSearcher`` consumes to decide retrieval strategy and weights.

    Attributes:
        raw_query:       The original user query string.
        processed_query: Cleaned / expanded query text (e.g. acronym expansion).
        intent:          Classified retrieval intent (semantic vs hybrid).
        dense_weight:    Suggested weight for dense scoring (0.0–1.0).
        sparse_weight:   Suggested weight for sparse scoring (0.0–1.0).
        confidence:      Classifier's confidence in the intent label.
        valid_at_date:   Optional temporal constraint from the user.
    """

    raw_query: str
    processed_query: str = ""
    intent: QueryIntent = QueryIntent.HYBRID
    dense_weight: float = 0.7
    sparse_weight: float = 0.3
    confidence: float = 1.0
    valid_at_date: datetime | None = None
