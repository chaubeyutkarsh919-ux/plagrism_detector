"""
Benchmark Visualization Module.
Generates publication-quality charts comparing Naive, Rabin-Karp, and KMP algorithms.
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
from typing import List, Dict
import matplotlib.pyplot as plt
import pandas as pd
from src.benchmark.benchmark_runner import BenchmarkDataPoint, BenchmarkExperimentResult


# Styling constants
ALGO_COLORS = {
    "Naïve String Matching": "#E63946",       # Coral Red
    "Rabin-Karp Algorithm": "#457B9D",        # Steel Blue
    "Knuth-Morris-Pratt (KMP)": "#2A9D8F"     # Emerald Green
}

ALGO_MARKERS = {
    "Naïve String Matching": "o",
    "Rabin-Karp Algorithm": "s",
    "Knuth-Morris-Pratt (KMP)": "^"
}


class BenchmarkPlotter:
    """
    Renders and exports graphical analyses of algorithmic benchmarks.
    """

    def __init__(self, output_dir: str = "results/plots"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    def plot_execution_time_vs_doc_size(
        self,
        results: List[BenchmarkDataPoint],
        save_name: str = "benchmark_doc_size.png"
    ) -> str:
        """Plots Execution Time (ms) vs. Document Size (n)."""
        df = pd.DataFrame([vars(r) for r in results])
        fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)

        for algo_name, group in df.groupby("algorithm"):
            color = ALGO_COLORS.get(algo_name, "#333333")
            marker = ALGO_MARKERS.get(algo_name, "o")
            ax.plot(
                group["doc_size_n"],
                group["execution_time_ms"],
                label=algo_name,
                color=color,
                marker=marker,
                linewidth=2.2,
                markersize=6
            )

        ax.set_title("Execution Time vs. Document Size ($n$)\n[Pattern Length $m = 25$]", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Document Size $n$ (Characters)", fontsize=12)
        ax.set_ylabel("Execution Time (milliseconds)", fontsize=12)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)

        plt.tight_layout()
        out_path = os.path.join(self.output_dir, save_name)
        fig.savefig(out_path)
        plt.close(fig)
        return out_path

    def plot_execution_time_vs_pattern_length(
        self,
        results: List[BenchmarkDataPoint],
        save_name: str = "benchmark_pattern_length.png"
    ) -> str:
        """Plots Execution Time (ms) vs. Pattern Length (m)."""
        df = pd.DataFrame([vars(r) for r in results])
        fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)

        for algo_name, group in df.groupby("algorithm"):
            color = ALGO_COLORS.get(algo_name, "#333333")
            marker = ALGO_MARKERS.get(algo_name, "o")
            ax.plot(
                group["pattern_length_m"],
                group["execution_time_ms"],
                label=algo_name,
                color=color,
                marker=marker,
                linewidth=2.2,
                markersize=6
            )

        ax.set_title("Execution Time vs. Pattern Length ($m$)\n[Fixed Document Size $n = 50,000$ chars]", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Pattern Length $m$ (Characters)", fontsize=12)
        ax.set_ylabel("Execution Time (milliseconds)", fontsize=12)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)

        plt.tight_layout()
        out_path = os.path.join(self.output_dir, save_name)
        fig.savefig(out_path)
        plt.close(fig)
        return out_path

    def plot_worst_case_analysis(
        self,
        results: List[BenchmarkDataPoint],
        save_name: str = "benchmark_worst_case.png"
    ) -> str:
        """Plots Worst-Case Performance (Adversarial Text A^n, Pattern A^(m-1)B)."""
        df = pd.DataFrame([vars(r) for r in results])
        fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)

        for algo_name, group in df.groupby("algorithm"):
            color = ALGO_COLORS.get(algo_name, "#333333")
            marker = ALGO_MARKERS.get(algo_name, "o")
            ax.plot(
                group["doc_size_n"],
                group["execution_time_ms"],
                label=algo_name,
                color=color,
                marker=marker,
                linewidth=2.4,
                markersize=6
            )

        ax.set_title("Adversarial Worst-Case Analysis: $O(n \\cdot m)$ Collapse\n[Text: $A^n$, Pattern: $A^{m-1}B$, $m = 100$]", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Document Size $n$ (Characters)", fontsize=12)
        ax.set_ylabel("Execution Time (milliseconds)", fontsize=12)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)

        plt.tight_layout()
        out_path = os.path.join(self.output_dir, save_name)
        fig.savefig(out_path)
        plt.close(fig)
        return out_path

    def plot_comparisons_count(
        self,
        results: List[BenchmarkDataPoint],
        save_name: str = "benchmark_comparisons.png"
    ) -> str:
        """Plots Elementary Comparisons Count vs. Document Size."""
        df = pd.DataFrame([vars(r) for r in results])
        fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)

        for algo_name, group in df.groupby("algorithm"):
            color = ALGO_COLORS.get(algo_name, "#333333")
            marker = ALGO_MARKERS.get(algo_name, "o")
            ax.plot(
                group["doc_size_n"],
                group["comparisons"],
                label=algo_name,
                color=color,
                marker=marker,
                linewidth=2.2,
                markersize=6
            )

        ax.set_title("Elementary Comparisons vs. Document Size ($n$)", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Document Size $n$ (Characters)", fontsize=12)
        ax.set_ylabel("Total Comparisons Count", fontsize=12)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)

        plt.tight_layout()
        out_path = os.path.join(self.output_dir, save_name)
        fig.savefig(out_path)
        plt.close(fig)
        return out_path

    def generate_dashboard(
        self,
        experiment_result: BenchmarkExperimentResult,
        save_name: str = "benchmark_summary_dashboard.png"
    ) -> str:
        """
        Creates a unified 4-panel executive dashboard summarizing all benchmark experiments.
        """
        fig, axs = plt.subplots(2, 2, figsize=(16, 12), dpi=300)

        # Panel 1: Time vs Document Size
        df_doc = pd.DataFrame([vars(r) for r in experiment_result.doc_size_results])
        for algo, grp in df_doc.groupby("algorithm"):
            axs[0, 0].plot(
                grp["doc_size_n"], grp["execution_time_ms"],
                label=algo, color=ALGO_COLORS.get(algo, "#333"),
                marker=ALGO_MARKERS.get(algo, "o"), linewidth=2
            )
        axs[0, 0].set_title("(A) Execution Time vs. Document Size (Natural Text)", fontweight="bold")
        axs[0, 0].set_xlabel("Document Size $n$ (Chars)")
        axs[0, 0].set_ylabel("Execution Time (ms)")
        axs[0, 0].grid(True, linestyle="--", alpha=0.5)
        axs[0, 0].legend()

        # Panel 2: Comparisons vs Document Size
        for algo, grp in df_doc.groupby("algorithm"):
            axs[0, 1].plot(
                grp["doc_size_n"], grp["comparisons"],
                label=algo, color=ALGO_COLORS.get(algo, "#333"),
                marker=ALGO_MARKERS.get(algo, "o"), linewidth=2
            )
        axs[0, 1].set_title("(B) Elementary Comparisons vs. Document Size", fontweight="bold")
        axs[0, 1].set_xlabel("Document Size $n$ (Chars)")
        axs[0, 1].set_ylabel("Total Comparisons")
        axs[0, 1].grid(True, linestyle="--", alpha=0.5)
        axs[0, 1].legend()

        # Panel 3: Time vs Pattern Length
        df_pat = pd.DataFrame([vars(r) for r in experiment_result.pattern_length_results])
        for algo, grp in df_pat.groupby("algorithm"):
            axs[1, 0].plot(
                grp["pattern_length_m"], grp["execution_time_ms"],
                label=algo, color=ALGO_COLORS.get(algo, "#333"),
                marker=ALGO_MARKERS.get(algo, "o"), linewidth=2
            )
        axs[1, 0].set_title("(C) Execution Time vs. Pattern Length ($m$)", fontweight="bold")
        axs[1, 0].set_xlabel("Pattern Length $m$ (Chars)")
        axs[1, 0].set_ylabel("Execution Time (ms)")
        axs[1, 0].grid(True, linestyle="--", alpha=0.5)
        axs[1, 0].legend()

        # Panel 4: Adversarial Worst Case
        df_wc = pd.DataFrame([vars(r) for r in experiment_result.worst_case_results])
        for algo, grp in df_wc.groupby("algorithm"):
            axs[1, 1].plot(
                grp["doc_size_n"], grp["execution_time_ms"],
                label=algo, color=ALGO_COLORS.get(algo, "#333"),
                marker=ALGO_MARKERS.get(algo, "o"), linewidth=2
            )
        axs[1, 1].set_title("(D) Adversarial Worst-Case Performance ($A^n$ vs $A^{m-1}B$)", fontweight="bold")
        axs[1, 1].set_xlabel("Document Size $n$ (Chars)")
        axs[1, 1].set_ylabel("Execution Time (ms)")
        axs[1, 1].grid(True, linestyle="--", alpha=0.5)
        axs[1, 1].legend()

        fig.suptitle("DAA Capstone Project: Comprehensive String Matching Benchmark Dashboard", fontsize=16, fontweight="bold", y=0.995)
        plt.tight_layout()
        out_path = os.path.join(self.output_dir, save_name)
        fig.savefig(out_path)
        plt.close(fig)
        return out_path
