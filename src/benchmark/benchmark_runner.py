"""
Empirical Benchmarking Module for String Matching Algorithms.
Systematically evaluates Naive, Rabin-Karp, and KMP algorithms across:
1. Document Size (n)
2. Pattern Length (m)
3. Worst-Case vs. Average-Case Scenarios
"""

import json
import os
import random
import string
import time
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Tuple
import pandas as pd
from src.algorithms.naive import NaiveMatcher
from src.algorithms.rabin_karp import RabinKarpMatcher
from src.algorithms.kmp import KMPMatcher


@dataclass
class BenchmarkDataPoint:
    algorithm: str
    doc_size_n: int
    pattern_length_m: int
    scenario: str
    execution_time_ms: float
    comparisons: int
    matches_found: int


@dataclass
class BenchmarkExperimentResult:
    doc_size_results: List[BenchmarkDataPoint]
    pattern_length_results: List[BenchmarkDataPoint]
    worst_case_results: List[BenchmarkDataPoint]


class BenchmarkRunner:
    """
    Orchestrates rigorous empirical benchmarking of string matching algorithms.
    """

    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        random.seed(random_seed)
        self.matchers = [
            NaiveMatcher(),
            RabinKarpMatcher(),
            KMPMatcher()
        ]

    @staticmethod
    def generate_natural_text(length: int) -> str:
        """Generates synthetic natural-like English text with vocabulary words."""
        sample_words = [
            "algorithm", "plagiarism", "matching", "knuth", "morris", "pratt", "rabin",
            "karp", "complexity", "execution", "performance", "computer", "science",
            "string", "search", "document", "analysis", "system", "detection", "theory",
            "empirical", "comparison", "linear", "quadratic", "hash", "polynomial",
            "modulus", "benchmark", "evaluation", "sublinear", "prefix", "suffix",
            "iteration", "optimization", "dataset", "experiment", "accuracy", "index"
        ]
        text_words = []
        curr_len = 0
        while curr_len < length:
            w = random.choice(sample_words)
            text_words.append(w)
            curr_len += len(w) + 1
        return " ".join(text_words)[:length]

    @staticmethod
    def generate_worst_case_input(n: int, m: int) -> Tuple[str, str]:
        """
        Generates adversarial worst-case input:
        Text = 'A' * n
        Pattern = 'A' * (m - 1) + 'B'
        """
        text = "A" * n
        pattern = ("A" * (m - 1)) + "B"
        return text, pattern

    def benchmark_document_size(
        self,
        doc_sizes: List[int] = None,
        fixed_pattern_len: int = 25,
        trials: int = 5
    ) -> List[BenchmarkDataPoint]:
        """
        Evaluates execution time and comparisons as document size n scales.
        """
        if doc_sizes is None:
            doc_sizes = [1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 200_000]

        results: List[BenchmarkDataPoint] = []

        for n in doc_sizes:
            text = self.generate_natural_text(n)
            # Pick a pattern that exists near 75% into the text
            pat_start = int(n * 0.75)
            pat_end = min(pat_start + fixed_pattern_len, n)
            pattern = text[pat_start:pat_end]
            if len(pattern) < fixed_pattern_len:
                pattern = pattern.ljust(fixed_pattern_len, "x")

            for matcher in self.matchers:
                times = []
                comparisons_recorded = 0
                matches_recorded = 0

                for _ in range(trials):
                    res = matcher.search(text, pattern)
                    times.append(res.time_taken_sec * 1000.0)  # ms
                    comparisons_recorded = res.comparisons
                    matches_recorded = len(res.matches)

                avg_time = sum(times) / len(times)
                results.append(BenchmarkDataPoint(
                    algorithm=matcher.name,
                    doc_size_n=n,
                    pattern_length_m=len(pattern),
                    scenario="natural_varying_doc_size",
                    execution_time_ms=avg_time,
                    comparisons=comparisons_recorded,
                    matches_found=matches_recorded
                ))

        return results

    def benchmark_pattern_length(
        self,
        pattern_lengths: List[int] = None,
        fixed_doc_size: int = 50_000,
        trials: int = 5
    ) -> List[BenchmarkDataPoint]:
        """
        Evaluates execution time and comparisons as pattern length m scales.
        """
        if pattern_lengths is None:
            pattern_lengths = [5, 10, 25, 50, 100, 250, 500, 1_000]

        results: List[BenchmarkDataPoint] = []
        text = self.generate_natural_text(fixed_doc_size)

        for m in pattern_lengths:
            pat_start = int(fixed_doc_size * 0.5)
            pattern = text[pat_start : pat_start + m]
            if len(pattern) < m:
                pattern = pattern.ljust(m, "y")

            for matcher in self.matchers:
                times = []
                comparisons_recorded = 0
                matches_recorded = 0

                for _ in range(trials):
                    res = matcher.search(text, pattern)
                    times.append(res.time_taken_sec * 1000.0)
                    comparisons_recorded = res.comparisons
                    matches_recorded = len(res.matches)

                avg_time = sum(times) / len(times)
                results.append(BenchmarkDataPoint(
                    algorithm=matcher.name,
                    doc_size_n=fixed_doc_size,
                    pattern_length_m=m,
                    scenario="natural_varying_pattern_len",
                    execution_time_ms=avg_time,
                    comparisons=comparisons_recorded,
                    matches_found=matches_recorded
                ))

        return results

    def benchmark_worst_case(
        self,
        doc_sizes: List[int] = None,
        pattern_len: int = 100,
        trials: int = 3
    ) -> List[BenchmarkDataPoint]:
        """
        Evaluates worst-case performance using adversarial inputs (A^n text and A^(m-1)B pattern).
        """
        if doc_sizes is None:
            doc_sizes = [5_000, 10_000, 20_000, 40_000, 80_000]

        results: List[BenchmarkDataPoint] = []

        for n in doc_sizes:
            text, pattern = self.generate_worst_case_input(n, pattern_len)

            for matcher in self.matchers:
                times = []
                comparisons_recorded = 0
                matches_recorded = 0

                for _ in range(trials):
                    res = matcher.search(text, pattern)
                    times.append(res.time_taken_sec * 1000.0)
                    comparisons_recorded = res.comparisons
                    matches_recorded = len(res.matches)

                avg_time = sum(times) / len(times)
                results.append(BenchmarkDataPoint(
                    algorithm=matcher.name,
                    doc_size_n=n,
                    pattern_length_m=pattern_len,
                    scenario="adversarial_worst_case",
                    execution_time_ms=avg_time,
                    comparisons=comparisons_recorded,
                    matches_found=matches_recorded
                ))

        return results

    def run_full_benchmark(
        self,
        output_dir: str = "results/data"
    ) -> BenchmarkExperimentResult:
        """
        Executes all benchmark suites and exports results to CSV and JSON.
        """
        os.makedirs(output_dir, exist_ok=True)

        print("[Benchmark] Running Experiment 1: Varying Document Size (n)...")
        doc_size_res = self.benchmark_document_size()

        print("[Benchmark] Running Experiment 2: Varying Pattern Length (m)...")
        pattern_len_res = self.benchmark_pattern_length()

        print("[Benchmark] Running Experiment 3: Adversarial Worst-Case Analysis...")
        worst_case_res = self.benchmark_worst_case()

        all_points = doc_size_res + pattern_len_res + worst_case_res
        df = pd.DataFrame([asdict(p) for p in all_points])

        # Export CSVs
        csv_path = os.path.join(output_dir, "benchmark_metrics.csv")
        df.to_csv(csv_path, index=False)

        # Export JSON
        json_path = os.path.join(output_dir, "benchmark_metrics.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump([asdict(p) for p in all_points], f, indent=2)

        print(f"[Benchmark] All experiments complete! Saved to {csv_path} and {json_path}")

        return BenchmarkExperimentResult(
            doc_size_results=doc_size_res,
            pattern_length_results=pattern_len_res,
            worst_case_results=worst_case_res
        )
