"""
Knuth-Morris-Pratt (KMP) Pattern Matching Algorithm.
"""

import time
from typing import List
from src.algorithms.base import BasePatternMatcher, SearchResult


class KMPMatcher(BasePatternMatcher):
    """
    Knuth-Morris-Pratt (KMP) String Matching Algorithm.

    Time Complexity:
      - Preprocessing Phase (LPS Table): O(m)
      - Searching Phase: O(n)
      - Overall Time: O(n + m) (Guaranteed linear time, no text backtracking)

    Space Complexity:
      - Auxiliary Space: O(m) for the Longest Prefix Suffix (LPS) array.
    """

    def __init__(self):
        super().__init__(name="Knuth-Morris-Pratt (KMP)")

    def compute_lps(self, pattern: str) -> List[int]:
        """
        Compute the Longest Proper Prefix which is also a Suffix (LPS) array.

        lps[i] stores the length of the longest proper prefix of pattern[0..i]
        that is also a suffix of pattern[0..i].
        """
        m = len(pattern)
        lps = [0] * m
        length = 0  # length of previous longest prefix suffix
        i = 1

        while i < m:
            if pattern[i] == pattern[length]:
                length += 1
                lps[i] = length
                i += 1
            else:
                if length != 0:
                    length = lps[length - 1]
                else:
                    lps[i] = 0
                    i += 1
        return lps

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
                time_taken_sec=0.0,
                lps_table=[]
            )

        start_time = time.perf_counter()

        # Phase 1: Precompute LPS array in O(m)
        lps = self.compute_lps(pattern)

        # Phase 2: Search text in O(n) without backtracking pointer i
        i = 0  # index for text
        j = 0  # index for pattern

        while i < n:
            comparisons += 1
            if pattern[j] == text[i]:
                i += 1
                j += 1

            if j == m:
                # Full pattern found
                matches.append(i - j)
                j = lps[j - 1]
            elif i < n:
                if pattern[j] != text[i]:
                    if j != 0:
                        j = lps[j - 1]
                    else:
                        i += 1

        elapsed_time = time.perf_counter() - start_time

        return SearchResult(
            algorithm_name=self.name,
            pattern=pattern,
            text_length=n,
            pattern_length=m,
            matches=matches,
            comparisons=comparisons,
            time_taken_sec=elapsed_time,
            lps_table=lps
        )
