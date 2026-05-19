"""
Service interface for the Query Classifier.

Analyses incoming queries and classifies them to determine the
optimal retrieval strategy (pure semantic vs hybrid).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ekis.domain.query import ClassifiedQuery


class IQueryClassifier(ABC):
    """
    Contract for query classification.

    Implementations may use heuristics (keyword density, query length)
    or a lightweight ML model to classify queries.
    """

    @abstractmethod
    async def classify(self, query: str) -> ClassifiedQuery:
        """
        Classify a raw query string and determine retrieval strategy.

        The classification determines:
        - ``intent``: semantic vs hybrid
        - ``dense_weight`` / ``sparse_weight``: scoring balance
        - ``processed_query``: cleaned/expanded query text

        Args:
            query: The raw user query.

        Returns:
            A ``ClassifiedQuery`` with intent, weights, and confidence.
        """
        ...
