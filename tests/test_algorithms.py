"""
Comprehensive Unit Tests for String Matching Algorithms.
Uses Python's standard unittest framework.
"""

import unittest
import random
import string
from src.algorithms.naive import NaiveMatcher
from src.algorithms.rabin_karp import RabinKarpMatcher
from src.algorithms.kmp import KMPMatcher


class TestStringMatchingAlgorithms(unittest.TestCase):
    """Verifies correctness, boundary behaviors, and parity of Naive, Rabin-Karp, and KMP."""

    def setUp(self):
        self.matchers = [
            NaiveMatcher(),
            RabinKarpMatcher(),
            KMPMatcher()
        ]

    def test_single_occurrence(self):
        text = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG"
        pattern = "BROWN FOX"
        for matcher in self.matchers:
            with self.subTest(matcher=matcher.name):
                res = matcher.search(text, pattern)
                self.assertEqual(res.matches, [10])

    def test_multiple_occurrences(self):
        text = "ABRACADABRA_ABRACADABRA"
        pattern = "ABRA"
        expected = [0, 7, 12, 19]
        for matcher in self.matchers:
            with self.subTest(matcher=matcher.name):
                res = matcher.search(text, pattern)
                self.assertEqual(res.matches, expected)

    def test_overlapping_occurrences(self):
        text = "AAAAAAA"
        pattern = "AAA"
        expected = [0, 1, 2, 3, 4]
        for matcher in self.matchers:
            with self.subTest(matcher=matcher.name):
                res = matcher.search(text, pattern)
                self.assertEqual(res.matches, expected)

    def test_pattern_not_found(self):
        text = "HELLO WORLD"
        pattern = "PYTHON"
        for matcher in self.matchers:
            with self.subTest(matcher=matcher.name):
                res = matcher.search(text, pattern)
                self.assertEqual(res.matches, [])

    def test_pattern_longer_than_text(self):
        text = "SHORT"
        pattern = "VERY LONG PATTERN EXCEEDING TEXT"
        for matcher in self.matchers:
            with self.subTest(matcher=matcher.name):
                res = matcher.search(text, pattern)
                self.assertEqual(res.matches, [])
                self.assertEqual(res.comparisons, 0)

    def test_empty_pattern_or_text(self):
        for matcher in self.matchers:
            with self.subTest(matcher=matcher.name):
                self.assertEqual(matcher.search("", "TEST").matches, [])
                self.assertEqual(matcher.search("TEST", "").matches, [])
                self.assertEqual(matcher.search("", "").matches, [])

    def test_pattern_equals_text(self):
        text = "EXACT MATCH STRING"
        pattern = "EXACT MATCH STRING"
        for matcher in self.matchers:
            with self.subTest(matcher=matcher.name):
                res = matcher.search(text, pattern)
                self.assertEqual(res.matches, [0])

    def test_kmp_lps_computation(self):
        kmp = KMPMatcher()
        # Test case: "ABABCABAB"
        # Prefixes & Suffixes
        lps = kmp.compute_lps("ABABCABAB")
        expected_lps = [0, 0, 1, 2, 0, 1, 2, 3, 4]
        self.assertEqual(lps, expected_lps)

        # Test case: "AAAA"
        self.assertEqual(kmp.compute_lps("AAAA"), [0, 1, 2, 3])

        # Test case: "ABCDE"
        self.assertEqual(kmp.compute_lps("ABCDE"), [0, 0, 0, 0, 0])

    def test_rabin_karp_spurious_hits(self):
        rk = RabinKarpMatcher()
        text = "AABCAAAB"
        pattern = "AAB"
        res = rk.search(text, pattern)
        self.assertEqual(res.matches, [0, 5])
        # Spurious hits should be an integer >= 0
        self.assertGreaterEqual(res.spurious_hits, 0)

    def test_randomized_fuzz_parity(self):
        """Cross-verifies that all three algorithms return identical matches across 50 random test cases."""
        random.seed(12345)
        alphabet = "ABCDE"
        for trial in range(50):
            text_len = random.randint(20, 200)
            pat_len = random.randint(1, 15)
            text = "".join(random.choice(alphabet) for _ in range(text_len))
            # 50% chance pattern is taken from text, 50% chance random
            if random.random() < 0.5:
                idx = random.randint(0, text_len - pat_len)
                pattern = text[idx : idx + pat_len]
            else:
                pattern = "".join(random.choice(alphabet) for _ in range(pat_len))

            naive_res = self.matchers[0].search(text, pattern).matches
            rk_res = self.matchers[1].search(text, pattern).matches
            kmp_res = self.matchers[2].search(text, pattern).matches

            self.assertEqual(
                naive_res, rk_res,
                f"Discrepancy between Naive and Rabin-Karp on trial {trial}: text='{text}', pat='{pattern}'"
            )
            self.assertEqual(
                naive_res, kmp_res,
                f"Discrepancy between Naive and KMP on trial {trial}: text='{text}', pat='{pattern}'"
            )


if __name__ == "__main__":
    unittest.main()
