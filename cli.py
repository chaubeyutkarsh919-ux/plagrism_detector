#!/usr/bin/env python3
"""
Command-Line Interface (CLI) for Plagiarism Detection & String Matching Benchmark.
"""

import argparse
import sys
import os

from src.detector import PlagiarismDetector, TextPreprocessor
from src.algorithms import NaiveMatcher, RabinKarpMatcher, KMPMatcher
from src.benchmark import BenchmarkRunner, BenchmarkPlotter


def load_file_content(path: str) -> str:
    if not os.path.exists(path):
        print(f"Error: File not found: {path}", file=sys.stderr)
        sys.exit(1)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def run_detection(args):
    doc1_text = load_file_content(args.doc1)
    doc2_text = load_file_content(args.doc2)

    preprocessor = TextPreprocessor(
        to_lowercase=not args.case_sensitive,
        remove_punctuation=args.clean_punct,
        remove_stopwords=args.remove_stopwords
    )

    detector = PlagiarismDetector(
        preprocessor=preprocessor,
        k_gram_size=args.k,
        k_gram_type=args.type
    )

    doc1_name = os.path.basename(args.doc1)
    doc2_name = os.path.basename(args.doc2)

    print("=" * 70)
    print(f"  DAA Plagiarism Detection Engine: {doc1_name} vs {doc2_name}")
    print("=" * 70)

    if args.algo == "all":
        comp = detector.compare_all_algorithms(doc1_text, doc2_text, doc1_name, doc2_name)
        print(f"Algorithms Parity Verified: {comp.algorithms_match}\n")
        print(f"{'Algorithm':<28} | {'Score':<8} | {'Severity':<14} | {'Time (ms)':<10} | {'Comparisons':<12}")
        print("-" * 80)
        for name, rep in comp.reports.items():
            print(f"{name:<28} | {rep.plagiarism_percentage:>6.2f}% | {rep.severity:<14} | {rep.execution_time_sec*1000:>8.2f}ms | {rep.total_comparisons:>11,}")

        # Show match snippets from the first report
        first_rep = list(comp.reports.values())[0]
        print("\n" + "=" * 70)
        print(f"Detected Plagiarized Blocks ({first_rep.merged_matches_count} passages):")
        print("=" * 70)
        for i, m in enumerate(first_rep.matches[:args.max_display], 1):
            snippet = m.matched_text_doc1.replace("\n", " ").strip()
            if len(snippet) > 85:
                snippet = snippet[:82] + "..."
            print(f"[{i}] Doc1[{m.doc1_start}:{m.doc1_end}] -> Doc2[{m.doc2_start}:{m.doc2_end}]: \"{snippet}\"")
        if len(first_rep.matches) > args.max_display:
            print(f"... and {len(first_rep.matches) - args.max_display} more matches.")
    else:
        matcher = detector.get_matcher(args.algo)
        rep = detector.detect(doc1_text, doc2_text, matcher, doc1_name, doc2_name)
        print(rep.get_summary())
        print(f"Detected Plagiarized Blocks ({rep.merged_matches_count} passages):")
        for i, m in enumerate(rep.matches[:args.max_display], 1):
            snippet = m.matched_text_doc1.replace("\n", " ").strip()
            if len(snippet) > 85:
                snippet = snippet[:82] + "..."
            print(f"[{i}] Doc1[{m.doc1_start}:{m.doc1_end}] -> Doc2[{m.doc2_start}:{m.doc2_end}]: \"{snippet}\"")
        if len(rep.matches) > args.max_display:
            print(f"... and {len(rep.matches) - args.max_display} more matches.")


def run_benchmark(args):
    print("=" * 70)
    print("  Executing String Matching Algorithmic Benchmarks")
    print("=" * 70)
    runner = BenchmarkRunner()
    result = runner.run_full_benchmark(output_dir=args.data_dir)

    print("\nRendering Publication Charts...")
    plotter = BenchmarkPlotter(output_dir=args.plot_dir)
    p1 = plotter.plot_execution_time_vs_doc_size(result.doc_size_results)
    p2 = plotter.plot_execution_time_vs_pattern_length(result.pattern_length_results)
    p3 = plotter.plot_worst_case_analysis(result.worst_case_results)
    p4 = plotter.plot_comparisons_count(result.doc_size_results)
    p5 = plotter.generate_dashboard(result)

    print(f"Plots saved successfully:")
    print(f"  - {p1}")
    print(f"  - {p2}")
    print(f"  - {p3}")
    print(f"  - {p4}")
    print(f"  - {p5}")


def run_demo(args):
    print("=" * 70)
    print("  RUNNING DEMONSTRATION WITH PRESET SAMPLE DOCUMENTS")
    print("=" * 70)

    doc_orig = "sample_docs/original_document.txt"
    doc_verb = "sample_docs/plagiarized_verbatim.txt"
    doc_part = "sample_docs/plagiarized_partial.txt"
    doc_unrel = "sample_docs/unrelated_document.txt"

    pairs = [
        ("Verbatim Plagiarism Test", doc_verb, doc_orig),
        ("Partial Plagiarism Test", doc_part, doc_orig),
        ("Unrelated Documents Test", doc_unrel, doc_orig),
    ]

    detector = PlagiarismDetector(k_gram_size=5, k_gram_type="word")

    for title, d1_path, d2_path in pairs:
        print(f"\n>>> Scenario: {title}")
        t1 = load_file_content(d1_path)
        t2 = load_file_content(d2_path)
        comp = detector.compare_all_algorithms(t1, t2, os.path.basename(d1_path), os.path.basename(d2_path))
        print(f"{'Algorithm':<28} | {'Score':<8} | {'Severity':<14} | {'Time (ms)':<10} | {'Comparisons':<12}")
        print("-" * 80)
        for name, rep in comp.reports.items():
            print(f"{name:<28} | {rep.plagiarism_percentage:>6.2f}% | {rep.severity:<14} | {rep.execution_time_sec*1000:>8.2f}ms | {rep.total_comparisons:>11,}")


def main():
    parser = argparse.ArgumentParser(
        description="Plagiarism Detection System & String Matching Benchmark (Naïve, Rabin-Karp, KMP)"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Detect Command
    detect_parser = subparsers.add_parser("detect", help="Run plagiarism detection between two documents")
    detect_parser.add_argument("--doc1", required=True, help="Path to suspicious document")
    detect_parser.add_argument("--doc2", required=True, help="Path to original source document")
    detect_parser.add_argument("--algo", choices=["naive", "rabin_karp", "kmp", "all"], default="all", help="Algorithm to use")
    detect_parser.add_argument("-k", type=int, default=5, help="K-gram / Shingle size (default: 5)")
    detect_parser.add_argument("--type", choices=["word", "char"], default="word", help="K-gram token unit")
    detect_parser.add_argument("--case-sensitive", action="store_true", help="Enable case sensitive matching")
    detect_parser.add_argument("--clean-punct", action="store_true", help="Strip punctuation before matching")
    detect_parser.add_argument("--remove-stopwords", action="store_true", help="Filter out common English stop words")
    detect_parser.add_argument("--max-display", type=int, default=5, help="Max matching passages to print in terminal")
    detect_parser.set_defaults(func=run_detection)

    # Benchmark Command
    bench_parser = subparsers.add_parser("benchmark", help="Execute algorithmic benchmarks and generate charts")
    bench_parser.add_argument("--data-dir", default="results/data", help="Directory for benchmark CSV/JSON output")
    bench_parser.add_argument("--plot-dir", default="results/plots", help="Directory for rendered charts")
    bench_parser.set_defaults(func=run_benchmark)

    # Demo Command
    demo_parser = subparsers.add_parser("demo", help="Run automated demonstration on sample corpus")
    demo_parser.set_defaults(func=run_demo)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
