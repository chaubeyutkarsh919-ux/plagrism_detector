"""
Naïve (Brute Force) Pattern Matching Algorithm.
"""

import time
from src.algorithms.base import BasePatternMatcher, SearchResult


class NaiveMatcher(BasePatternMatcher):
    """
    Naïve String Matching Algorithm.

    Time Complexity:
      - Best Case: O(n) (mismatch on first character)
      - Worst Case: O((n - m + 1) * m) (mismatch on last character or repeated matches)
      - Average Case: O(n + m) for natural language text

    Space Complexity:
      - O(1) auxiliary space.
    """

    def __init__(self):
        super().__init__(name="Naïve String Matching")

    def search(self, text: str, pattern: str) -> SearchResult:
        n = len(text)
        m = len(pattern)
        matches = []
        comparisons = 0

        # Boundary checks
        if m == 0 or n == 0 or m > n:
            return SearchResult(
                algorithm_name=self.name,
                pattern=pattern,
                text_length=n,
                pattern_length=m,
                matches=[],
                comparisons=0,
                time_taken_sec=0.0
            )

        start_time = time.perf_counter()

        # Slide pattern over text one character at a time
        for i in range(n - m + 1):
            match = True
            for j in range(m):
                comparisons += 1
                if text[i + j] != pattern[j]:
                    match = False
                    break
            if match:
                matches.append(i)

        elapsed_time = time.perf_counter() - start_time

        return SearchResult(
            algorithm_name=self.name,
            pattern=pattern,
            text_length=n,
            pattern_length=m,
            matches=matches,
            comparisons=comparisons,
            time_taken_sec=elapsed_time
        )
