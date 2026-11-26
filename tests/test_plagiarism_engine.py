"""
Unit Tests for Preprocessor and Plagiarism Detection Engine.
"""

import unittest
from src.detector.preprocessor import TextPreprocessor
from src.detector.plagiarism_engine import PlagiarismDetector
from src.algorithms.naive import NaiveMatcher
from src.algorithms.rabin_karp import RabinKarpMatcher
from src.algorithms.kmp import KMPMatcher


class TestPlagiarismEngine(unittest.TestCase):
    """Tests the end-to-end plagiarism detection pipeline."""

    def setUp(self):
        self.preprocessor = TextPreprocessor()
        self.detector = PlagiarismDetector(
            preprocessor=self.preprocessor,
            k_gram_size=4,
            k_gram_type="word"
        )

        self.source_text = (
            "The quick brown fox jumps over the lazy dog. "
            "Data structures and algorithms are essential for software engineering. "
            "Knuth Morris Pratt provides linear time pattern matching."
        )

    def test_verbatim_plagiarism(self):
        """Verbatim copying should yield near 100% similarity."""
        report = self.detector.detect(
            doc1_text=self.source_text,
            doc2_text=self.source_text,
            algorithm=KMPMatcher()
        )
        self.assertGreaterEqual(report.plagiarism_percentage, 95.0)
        self.assertEqual(report.severity, "Critical / Severe")
        self.assertGreater(len(report.matches), 0)

    def test_unrelated_documents(self):
        """Completely different documents should yield 0% similarity."""
        unrelated_text = (
            "Photosynthesis is a biological process utilized by green plants "
            "to convert radiant solar energy into chemical energy."
        )
        report = self.detector.detect(
            doc1_text=unrelated_text,
            doc2_text=self.source_text,
            algorithm=KMPMatcher()
        )
        self.assertEqual(report.plagiarism_percentage, 0.0)
        self.assertEqual(report.severity, "Negligible")
        self.assertEqual(len(report.matches), 0)

    def test_partial_plagiarism(self):
        """Partial copying should yield moderate plagiarism."""
        suspicious_text = (
            "Introduction: The quick brown fox jumps over the lazy dog. "
            "In this research, we propose brand new neural network paradigms "
            "for deep reinforcement learning."
        )
        report = self.detector.detect(
            doc1_text=suspicious_text,
            doc2_text=self.source_text,
            algorithm=NaiveMatcher()
        )
        self.assertGreater(report.plagiarism_percentage, 15.0)
        self.assertLess(report.plagiarism_percentage, 80.0)
        self.assertIn("quick brown fox jumps over the lazy dog", report.matches[0].matched_text_doc1.lower())

    def test_algorithms_consistency(self):
        """Naïve, Rabin-Karp, and KMP must yield identical plagiarism percentage and matches."""
        suspicious_text = (
            "We note that Knuth Morris Pratt provides linear time pattern matching. "
            "Other topics are irrelevant."
        )
        comp = self.detector.compare_all_algorithms(suspicious_text, self.source_text)
        self.assertTrue(comp.algorithms_match)

        scores = [r.plagiarism_percentage for r in comp.reports.values()]
        self.assertAlmostEqual(scores[0], scores[1], places=2)
        self.assertAlmostEqual(scores[1], scores[2], places=2)

    def test_preprocessor_kgrams(self):
        text = "One two three four five six"
        kgrams = self.preprocessor.generate_word_k_grams(text, k=3)
        self.assertEqual(len(kgrams), 4)
        self.assertEqual(kgrams[0][0], "one two three")
        self.assertEqual(kgrams[3][0], "four five six")

    def test_preprocessor_char_kgrams(self):
        text = "ABCDEFGHIJ"
        kgrams = self.preprocessor.generate_char_k_grams(text, k=5)
        self.assertEqual(len(kgrams), 6)
        self.assertEqual(kgrams[0][0], "ABCDE")
        self.assertEqual(kgrams[5][0], "FGHIJ")


if __name__ == "__main__":
    unittest.main()
