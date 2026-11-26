"""
Plagiarism Detection Engine.
Integrates Naive, Rabin-Karp, and KMP string matching algorithms to identify
and quantify similarities between documents.
"""

import time
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any
from src.algorithms.base import BasePatternMatcher
from src.algorithms.naive import NaiveMatcher
from src.algorithms.rabin_karp import RabinKarpMatcher
from src.algorithms.kmp import KMPMatcher
from src.detector.preprocessor import TextPreprocessor


@dataclass
class PlagiarismMatch:
    """Represents a consolidated continuous plagiarized passage."""
    doc1_start: int
    doc1_end: int
    doc2_start: int
    doc2_end: int
    matched_text_doc1: str
    matched_text_doc2: str
    length: int


@dataclass
class PlagiarismReport:
    """Comprehensive plagiarism analysis report."""
    doc1_name: str
    doc2_name: str
    algorithm_name: str
    k_gram_size: int
    k_gram_type: str
    total_doc1_chars: int
    total_doc2_chars: int
    raw_matches_count: int
    merged_matches_count: int
    plagiarized_chars: int
    plagiarism_percentage: float
    jaccard_similarity: float
    containment_score: float
    matches: List[PlagiarismMatch] = field(default_factory=list)
    total_comparisons: int = 0
    execution_time_sec: float = 0.0
    severity: str = "Negligible"

    def get_summary(self) -> str:
        return (
            f"Plagiarism Detection Report:\n"
            f"  Algorithm: {self.algorithm_name}\n"
            f"  Plagiarism Score: {self.plagiarism_percentage:.2f}%\n"
            f"  Severity: {self.severity}\n"
            f"  Jaccard Index: {self.jaccard_similarity:.4f}\n"
            f"  Containment: {self.containment_score:.4f}\n"
            f"  Merged Matching Blocks: {self.merged_matches_count}\n"
            f"  Total Comparisons: {self.total_comparisons:,}\n"
            f"  Execution Time: {self.execution_time_sec * 1000:.2f} ms\n"
        )


@dataclass
class AlgorithmComparisonReport:
    """Side-by-side comparison of Naïve, Rabin-Karp, and KMP for the same document pair."""
    doc1_name: str
    doc2_name: str
    reports: Dict[str, PlagiarismReport]
    algorithms_match: bool  # True if all three algorithms found identical match coverage


class PlagiarismDetector:
    """
    Core engine that leverages string matching algorithms to detect plagiarized content.
    """

    def __init__(
        self,
        preprocessor: Optional[TextPreprocessor] = None,
        k_gram_size: int = 5,
        k_gram_type: str = "word"  # 'word' or 'char'
    ):
        self.preprocessor = preprocessor or TextPreprocessor()
        self.k_gram_size = k_gram_size
        self.k_gram_type = k_gram_type

    @staticmethod
    def get_matcher(algo_name: str) -> BasePatternMatcher:
        """Factory method to get the pattern matcher by name."""
        name_lower = algo_name.lower().replace("-", "_").replace(" ", "_")
        if "naive" in name_lower:
            return NaiveMatcher()
        elif "rabin" in name_lower or "karp" in name_lower:
            return RabinKarpMatcher()
        elif "kmp" in name_lower or "knuth" in name_lower:
            return KMPMatcher()
        else:
            raise ValueError(f"Unknown algorithm: {algo_name}. Choose from 'naive', 'rabin_karp', 'kmp'.")

    def _merge_overlapping_intervals(
        self,
        intervals: List[Tuple[int, int, int, int]],
        doc1_text: str,
        doc2_text: str
    ) -> List[PlagiarismMatch]:
        """
        Merges overlapping or contiguous matching intervals into cohesive plagiarism blocks.

        Input interval tuple: (doc1_start, doc1_end, doc2_start, doc2_end)
        """
        if not intervals:
            return []

        # Sort primarily by doc1_start, then doc2_start
        sorted_intervals = sorted(intervals, key=lambda x: (x[0], x[2]))

        merged: List[Tuple[int, int, int, int]] = []
        curr_d1_s, curr_d1_e, curr_d2_s, curr_d2_e = sorted_intervals[0]

        for d1_s, d1_e, d2_s, d2_e in sorted_intervals[1:]:
            # If current block overlaps or is contiguous in doc1 and aligned in doc2
            if d1_s <= curr_d1_e:
                # Merge and extend
                curr_d1_e = max(curr_d1_e, d1_e)
                curr_d2_e = max(curr_d2_e, d2_e)
            else:
                merged.append((curr_d1_s, curr_d1_e, curr_d2_s, curr_d2_e))
                curr_d1_s, curr_d1_e, curr_d2_s, curr_d2_e = d1_s, d1_e, d2_s, d2_e

        merged.append((curr_d1_s, curr_d1_e, curr_d2_s, curr_d2_e))

        result = []
        for d1_s, d1_e, d2_s, d2_e in merged:
            t1 = doc1_text[d1_s:d1_e]
            t2 = doc2_text[d2_s:d2_e]
            result.append(PlagiarismMatch(
                doc1_start=d1_s,
                doc1_end=d1_e,
                doc2_start=d2_s,
                doc2_end=d2_e,
                matched_text_doc1=t1,
                matched_text_doc2=t2,
                length=len(t1)
            ))
        return result

    def _calculate_severity(self, percentage: float) -> str:
        """Classify plagiarism severity based on coverage percentage."""
        if percentage < 5.0:
            return "Negligible"
        elif percentage < 20.0:
            return "Low"
        elif percentage < 45.0:
            return "Moderate"
        elif percentage < 75.0:
            return "High"
        else:
            return "Critical / Severe"

    def detect(
        self,
        doc1_text: str,
        doc2_text: str,
        algorithm: BasePatternMatcher,
        doc1_name: str = "Document 1 (Suspicious)",
        doc2_name: str = "Document 2 (Source)"
    ) -> PlagiarismReport:
        """
        Executes plagiarism detection between Document 1 and Document 2 using the specified algorithm.
        """
        start_wall_time = time.perf_counter()

        # Step 1: Preprocess and extract k-grams from Document 1
        if self.k_gram_type == "word":
            k_grams = self.preprocessor.generate_word_k_grams(doc1_text, k=self.k_gram_size)
        else:
            k_grams = self.preprocessor.generate_char_k_grams(doc1_text, k=self.k_gram_size)

        # Normalize Document 2 for matching (or search in cleaned text)
        clean_doc2 = doc2_text.lower() if self.preprocessor.to_lowercase else doc2_text

        raw_match_intervals: List[Tuple[int, int, int, int]] = []
        total_comparisons = 0
        raw_matches_count = 0

        # Unique k-grams set for Jaccard calculation
        doc1_kgrams_set = set()
        matched_kgrams_set = set()

        for pattern, d1_start, d1_end in k_grams:
            doc1_kgrams_set.add(pattern)
            search_pattern = pattern.lower() if self.preprocessor.to_lowercase else pattern

            # Run chosen string matching algorithm
            search_res = algorithm.search(clean_doc2, search_pattern)
            total_comparisons += search_res.comparisons

            if search_res.matches:
                raw_matches_count += len(search_res.matches)
                matched_kgrams_set.add(pattern)
                # Take the first occurrence in doc2 (or all occurrences)
                for d2_match_idx in search_res.matches:
                    d2_start = d2_match_idx
                    d2_end = d2_match_idx + len(search_pattern)
                    raw_match_intervals.append((d1_start, d1_end, d2_start, d2_end))

        # Step 2: Merge overlapping intervals
        merged_matches = self._merge_overlapping_intervals(raw_match_intervals, doc1_text, doc2_text)

        # Step 3: Compute plagiarized character coverage in Document 1
        covered_indices = set()
        for match in merged_matches:
            for idx in range(match.doc1_start, match.doc1_end):
                covered_indices.add(idx)

        plagiarized_chars = len(covered_indices)
        total_d1_chars = len(doc1_text.strip())
        plagiarism_percentage = (plagiarized_chars / total_d1_chars * 100.0) if total_d1_chars > 0 else 0.0

        # Jaccard and containment metrics
        if self.k_gram_type == "word":
            doc2_kgrams = {kg[0] for kg in self.preprocessor.generate_word_k_grams(doc2_text, k=self.k_gram_size)}
        else:
            doc2_kgrams = {kg[0] for kg in self.preprocessor.generate_char_k_grams(doc2_text, k=self.k_gram_size)}

        intersection = len(doc1_kgrams_set.intersection(doc2_kgrams))
        union = len(doc1_kgrams_set.union(doc2_kgrams))
        jaccard = (intersection / union) if union > 0 else 0.0
        containment = (intersection / len(doc1_kgrams_set)) if doc1_kgrams_set else 0.0

        elapsed_time = time.perf_counter() - start_wall_time
        severity = self._calculate_severity(plagiarism_percentage)

        return PlagiarismReport(
            doc1_name=doc1_name,
            doc2_name=doc2_name,
            algorithm_name=algorithm.name,
            k_gram_size=self.k_gram_size,
            k_gram_type=self.k_gram_type,
            total_doc1_chars=len(doc1_text),
            total_doc2_chars=len(doc2_text),
            raw_matches_count=raw_matches_count,
            merged_matches_count=len(merged_matches),
            plagiarized_chars=plagiarized_chars,
            plagiarism_percentage=min(plagiarism_percentage, 100.0),
            jaccard_similarity=jaccard,
            containment_score=containment,
            matches=merged_matches,
            total_comparisons=total_comparisons,
            execution_time_sec=elapsed_time,
            severity=severity
        )

    def compare_all_algorithms(
        self,
        doc1_text: str,
        doc2_text: str,
        doc1_name: str = "Doc 1",
        doc2_name: str = "Doc 2"
    ) -> AlgorithmComparisonReport:
        """
        Runs Naïve, Rabin-Karp, and KMP sequentially on the exact same pair of documents,
        validates equivalence of detected plagiarism, and benchmarks their performance.
        """
        algorithms = [
            NaiveMatcher(),
            RabinKarpMatcher(),
            KMPMatcher()
        ]

        reports: Dict[str, PlagiarismReport] = {}
        for algo in algorithms:
            report = self.detect(doc1_text, doc2_text, algo, doc1_name, doc2_name)
            reports[algo.name] = report

        # Verify whether all three algorithms produced identical plagiarism percentage and match count
        percentages = [r.plagiarism_percentage for r in reports.values()]
        merged_counts = [r.merged_matches_count for r in reports.values()]

        # Allow minor floating point tolerance
        percentages_match = max(percentages) - min(percentages) < 1e-4
        counts_match = len(set(merged_counts)) <= 1

        return AlgorithmComparisonReport(
            doc1_name=doc1_name,
            doc2_name=doc2_name,
            reports=reports,
            algorithms_match=percentages_match and counts_match
        )
