"""
Rabin-Karp Pattern Matching Algorithm using Rolling Hash.
"""

import time
from src.algorithms.base import BasePatternMatcher, SearchResult


class RabinKarpMatcher(BasePatternMatcher):
    """
    Rabin-Karp String Matching Algorithm using Rolling Hash.

    Time Complexity:
      - Best/Average Case: O(n + m)
      - Worst Case: O(n * m) (occurs when hash collision rate is high)

    Space Complexity:
      - O(1) auxiliary space.

    Mathematical Formulation:
      H(s) = sum_{k=0}^{m-1} s[k] * d^(m - 1 - k) mod q
      H(s_{i+1}) = (d * (H(s_i) - s[i] * h) + s[i+m]) mod q
      where h = d^(m-1) mod q, d is alphabet radix (256), and q is a large prime.
    """

    def __init__(self, radix: int = 256, prime_modulus: int = 1_000_000_007):
        """
        Initialize Rabin-Karp matcher.

        Args:
            radix: Alphabet size (default 256 for ASCII/byte space).
            prime_modulus: Large prime to prevent hash overflow while minimizing collisions.
        """
        super().__init__(name="Rabin-Karp Algorithm")
        self.d = radix
        self.q = prime_modulus

    def search(self, text: str, pattern: str) -> SearchResult:
        n = len(text)
        m = len(pattern)
        matches = []
        comparisons = 0
        spurious_hits = 0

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
                spurious_hits=0
            )

        start_time = time.perf_counter()

        d = self.d
        q = self.q

        # h = d^(m-1) % q
        h = pow(d, m - 1, q)

        p_hash = 0
        t_hash = 0

        # Calculate initial hash values of pattern and first window of text
        for i in range(m):
            p_hash = (d * p_hash + ord(pattern[i])) % q
            t_hash = (d * t_hash + ord(text[i])) % q

        # Slide pattern over text
        for i in range(n - m + 1):
            comparisons += 1  # Hash comparison
            if p_hash == t_hash:
                # Check character-by-character to eliminate false positives
                is_actual_match = True
                for j in range(m):
                    comparisons += 1
                    if text[i + j] != pattern[j]:
                        is_actual_match = False
                        spurious_hits += 1
                        break
                if is_actual_match:
                    matches.append(i)

            # Compute hash for next window: remove leading character, add trailing character
            if i < n - m:
                t_hash = (d * (t_hash - ord(text[i]) * h) + ord(text[i + m])) % q
                # Handle negative modulus in Python (Python % is always non-negative, but explicit safeguard)
                if t_hash < 0:
                    t_hash += q

        elapsed_time = time.perf_counter() - start_time

        return SearchResult(
            algorithm_name=self.name,
            pattern=pattern,
            text_length=n,
            pattern_length=m,
            matches=matches,
            comparisons=comparisons,
            time_taken_sec=elapsed_time,
            spurious_hits=spurious_hits
        )
