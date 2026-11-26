"""
Base classes and result representations for String Matching Algorithms.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List


@dataclass
class SearchResult:
    """Encapsulates the metrics and matched indices from pattern searching."""
    algorithm_name: str
    pattern: str
    text_length: int
    pattern_length: int
    matches: List[int] = field(default_factory=list)
    comparisons: int = 0
    time_taken_sec: float = 0.0
    spurious_hits: int = 0  # Specifically relevant for Rabin-Karp
    lps_table: List[int] = field(default_factory=list)  # Relevant for KMP


class BasePatternMatcher(ABC):
    """Abstract base class for all exact string matching algorithms."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def search(self, text: str, pattern: str) -> SearchResult:
        """
        Search for all occurrences of pattern in text.

        Args:
            text: Source document or text string to search within.
            pattern: Substring or pattern to find.

        Returns:
            SearchResult containing match starting indices and performance metrics.
        """
        pass
