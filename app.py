"""
Streamlit Web Application: Plagiarism Detection System Using String Matching Algorithms
(Naïve, Rabin-Karp, and Knuth-Morris-Pratt).
"""

import os
import sys
import time
import html
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Ensure src is in python path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.algorithms.naive import NaiveMatcher
from src.algorithms.rabin_karp import RabinKarpMatcher
from src.algorithms.kmp import KMPMatcher
from src.detector.preprocessor import TextPreprocessor
from src.detector.plagiarism_engine import PlagiarismDetector
from src.benchmark.benchmark_runner import BenchmarkRunner
from src.benchmark.plotter import BenchmarkPlotter, ALGO_COLORS


st.set_page_config(
    page_title="Plagiarism Detection System | DAA Capstone",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .highlight-doc1 {
        background-color: #FED7AA;
        border-bottom: 2px solid #F97316;
        padding: 2px 4px;
        border-radius: 3px;
        font-weight: 500;
    }
    .highlight-doc2 {
        background-color: #BBF7D0;
        border-bottom: 2px solid #22C55E;
        padding: 2px 4px;
        border-radius: 3px;
        font-weight: 500;
    }
    .text-box {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 0.95rem;
        line-height: 1.6;
        padding: 1.2rem;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        background-color: #FFFFFF;
        max-height: 420px;
        overflow-y: auto;
    }
</style>
""", unsafe_allow_html=True)


def load_sample_file(filename: str) -> str:
    path = os.path.join("sample_docs", filename)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return ""


def render_highlighted_text(raw_text: str, matches: list, is_doc1: bool = True) -> str:
    """Renders HTML text with highlighted matching spans."""
    if not matches:
        return html.escape(raw_text).replace("\n", "<br>")

    # Collect character intervals
    intervals = []
    for m in matches:
        if is_doc1:
            intervals.append((m.doc1_start, m.doc1_end))
        else:
            intervals.append((m.doc2_start, m.doc2_end))

    # Sort and merge
    intervals.sort()
    merged = []
    for s, e in intervals:
        if not merged:
            merged.append([s, e])
        else:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])

    css_class = "highlight-doc1" if is_doc1 else "highlight-doc2"
    result_html = []
    last_idx = 0

    for s, e in merged:
        s = max(0, min(s, len(raw_text)))
        e = max(0, min(e, len(raw_text)))
        # Unhighlighted segment
        result_html.append(html.escape(raw_text[last_idx:s]))
        # Highlighted segment
        matched_str = html.escape(raw_text[s:e])
        result_html.append(f'<span class="{css_class}">{matched_str}</span>')
        last_idx = e

    result_html.append(html.escape(raw_text[last_idx:]))
    return "".join(result_html).replace("\n", "<br>")


# Sidebar Configuration
st.sidebar.title("🛠️ Configuration")
st.sidebar.markdown("**Project 6: Plagiarism Detection**")
st.sidebar.markdown("*Design and Analysis of Algorithms*")

algo_choice = st.sidebar.selectbox(
    "Select Algorithm",
    ["Compare All 3 Simultaneously", "Knuth-Morris-Pratt (KMP)", "Rabin-Karp Algorithm", "Naïve String Matching"]
)

st.sidebar.subheader("Matching Parameters")
k_gram_unit = st.sidebar.radio("K-Gram Token Unit", ["Word-level (k-words)", "Character-level (k-chars)"])
k_size = st.sidebar.slider(
    "K-Gram / Shingle Size (k)",
    min_value=2 if "Word" in k_gram_unit else 10,
    max_value=15 if "Word" in k_gram_unit else 80,
    value=5 if "Word" in k_gram_unit else 30,
    help="Higher values detect verbatim phrases; lower values detect finer similarities."
)

case_sensitive = st.sidebar.checkbox("Case Sensitive", value=False)
filter_stopwords = st.sidebar.checkbox("Filter Common Stopwords", value=False)
strip_punct = st.sidebar.checkbox("Clean Punctuation", value=False)

tabs = st.tabs([
    "🔎 Plagiarism Detector",
    "📊 Empirical Benchmarks & Comparison",
    "📚 Algorithm Deep Dive & Interactive LPS"
])

# ==============================================================================
# TAB 1: PLAGIARISM DETECTOR
# ==============================================================================
with tabs[0]:
    st.markdown('<div class="main-title">Plagiarism Detection System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Exact string matching algorithms: Naïve, Rabin-Karp, and Knuth-Morris-Pratt (KMP)</div>', unsafe_allow_html=True)

    preset = st.selectbox(
        "Load Preset Sample Document Pair",
        ["Custom Input", "Sample 1: Verbatim Copying (High Severity)", "Sample 2: Partial Plagiarism (Moderate)", "Sample 3: Completely Unrelated (Zero Similarity)"]
    )

    default_doc1 = ""
    default_doc2 = ""

    if preset == "Sample 1: Verbatim Copying (High Severity)":
        default_doc1 = load_sample_file("plagiarized_verbatim.txt")
        default_doc2 = load_sample_file("original_document.txt")
    elif preset == "Sample 2: Partial Plagiarism (Moderate)":
        default_doc1 = load_sample_file("plagiarized_partial.txt")
        default_doc2 = load_sample_file("original_document.txt")
    elif preset == "Sample 3: Completely Unrelated (Zero Similarity)":
        default_doc1 = load_sample_file("unrelated_document.txt")
        default_doc2 = load_sample_file("original_document.txt")

    col_doc1, col_doc2 = st.columns(2)
    with col_doc1:
        st.subheader("📄 Document 1 (Suspicious Query)")
        doc1_input = st.text_area("Suspicious text", value=default_doc1, height=220, placeholder="Paste suspicious text here...", label_visibility="collapsed")
    with col_doc2:
        st.subheader("📚 Document 2 (Reference Source)")
        doc2_input = st.text_area("Source text", value=default_doc2, height=220, placeholder="Paste reference text here...", label_visibility="collapsed")

    run_btn = st.button("🚀 Analyze Plagiarism", type="primary", use_container_width=True)

    if run_btn:
        if not doc1_input.strip() or not doc2_input.strip():
            st.warning("Please provide non-empty text in both documents.")
        else:
            preprocessor = TextPreprocessor(
                to_lowercase=not case_sensitive,
                remove_punctuation=strip_punct,
                remove_stopwords=filter_stopwords
            )
            k_type = "word" if "Word" in k_gram_unit else "char"
            detector = PlagiarismDetector(preprocessor=preprocessor, k_gram_size=k_size, k_gram_type=k_type)

            with st.spinner("Analyzing document patterns with string matching algorithms..."):
                if algo_choice == "Compare All 3 Simultaneously":
                    comp = detector.compare_all_algorithms(doc1_input, doc2_input, "Document 1", "Document 2")
                    first_rep = list(comp.reports.values())[0]

                    st.markdown("### 🎯 Multi-Algorithm Comparison Summary")
                    metrics_cols = st.columns(5)
                    metrics_cols[0].metric("Plagiarism Score", f"{first_rep.plagiarism_percentage:.1f}%")
                    metrics_cols[1].metric("Severity", first_rep.severity)
                    metrics_cols[2].metric("Jaccard Similarity", f"{first_rep.jaccard_similarity:.3f}")
                    metrics_cols[3].metric("Containment", f"{first_rep.containment_score:.3f}")
                    metrics_cols[4].metric("Matching Passages", f"{first_rep.merged_matches_count}")

                    # Comparison table
                    comp_rows = []
                    for name, rep in comp.reports.items():
                        comp_rows.append({
                            "Algorithm": name,
                            "Plagiarism %": f"{rep.plagiarism_percentage:.2f}%",
                            "Severity": rep.severity,
                            "Execution Time (ms)": f"{rep.execution_time_sec * 1000:.2f} ms",
                            "Elementary Comparisons": f"{rep.total_comparisons:,}",
                            "Matches Found": rep.merged_matches_count
                        })
                    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

                    active_report = first_rep
                else:
                    matcher = detector.get_matcher(algo_choice)
                    active_report = detector.detect(doc1_input, doc2_input, matcher, "Document 1", "Document 2")

                    st.markdown("### 🎯 Plagiarism Analysis Results")
                    metrics_cols = st.columns(6)
                    metrics_cols[0].metric("Plagiarism Score", f"{active_report.plagiarism_percentage:.1f}%")
                    metrics_cols[1].metric("Severity", active_report.severity)
                    metrics_cols[2].metric("Jaccard Index", f"{active_report.jaccard_similarity:.3f}")
                    metrics_cols[3].metric("Containment", f"{active_report.containment_score:.3f}")
                    metrics_cols[4].metric("Execution Time", f"{active_report.execution_time_sec * 1000:.2f} ms")
                    metrics_cols[5].metric("Comparisons", f"{active_report.total_comparisons:,}")

            # Highlighted Diff Visualization
            st.markdown("---")
            st.markdown("### 🔍 Side-by-Side Visual Passage Diff")
            st.caption("Orange highlights indicate plagiarized passages in Document 1; Green highlights represent matching passages in Document 2.")

            diff_c1, diff_c2 = st.columns(2)
            with diff_c1:
                st.markdown("**Document 1 Highlighted (Suspicious):**")
                html_doc1 = render_highlighted_text(doc1_input, active_report.matches, is_doc1=True)
                st.markdown(f'<div class="text-box">{html_doc1}</div>', unsafe_allow_html=True)
            with diff_c2:
                st.markdown("**Document 2 Highlighted (Source Reference):**")
                html_doc2 = render_highlighted_text(doc2_input, active_report.matches, is_doc1=False)
                st.markdown(f'<div class="text-box">{html_doc2}</div>', unsafe_allow_html=True)

            # Matching blocks table
            if active_report.matches:
                st.markdown("### 📋 Consolidated Matching Passages")
                block_rows = []
                for idx, m in enumerate(active_report.matches, 1):
                    block_rows.append({
                        "Match #": idx,
                        "Doc 1 Span": f"[{m.doc1_start}:{m.doc1_end}]",
                        "Doc 2 Span": f"[{m.doc2_start}:{m.doc2_end}]",
                        "Length (Chars)": m.length,
                        "Matched Excerpt": m.matched_text_doc1.replace("\n", " ")[:120] + ("..." if len(m.matched_text_doc1) > 120 else "")
                    })
                st.dataframe(pd.DataFrame(block_rows), use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 2: EMPIRICAL BENCHMARKS
# ==============================================================================
with tabs[1]:
    st.markdown('<div class="main-title">Empirical Algorithmic Benchmarks</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Systematic performance evaluation across Document Size (n), Pattern Length (m), and Adversarial Inputs</div>', unsafe_allow_html=True)

    benchmark_csv = os.path.join("results", "data", "benchmark_metrics.csv")
    dashboard_img = os.path.join("results", "plots", "benchmark_summary_dashboard.png")

    c_bench1, c_bench2 = st.columns([1, 3])
    with c_bench1:
        st.subheader("⚡ Run Live Benchmark")
        max_n = st.select_slider("Max Document Size (n)", options=[5_000, 10_000, 25_000, 50_000, 100_000], value=25_000)
        n_trials = st.slider("Trials per point (mean smoothing)", min_value=1, max_value=5, value=3)
        run_bench_btn = st.button("📊 Run Benchmark Suite", use_container_width=True)

        if run_bench_btn:
            with st.spinner("Executing benchmark across all 3 algorithms..."):
                runner = BenchmarkRunner()
                sizes = [1_000, 5_000, 10_000, max_n]
                res = runner.run_full_benchmark()
                plotter = BenchmarkPlotter()
                plotter.generate_dashboard(res)
                plotter.plot_execution_time_vs_doc_size(res.doc_size_results)
                plotter.plot_execution_time_vs_pattern_length(res.pattern_length_results)
                plotter.plot_worst_case_analysis(res.worst_case_results)
                plotter.plot_comparisons_count(res.doc_size_results)
                st.success("Benchmark completed and charts regenerated!")

    with c_bench2:
        if os.path.exists(dashboard_img):
            st.image(dashboard_img, caption="Unified Algorithmic Performance Dashboard", use_container_width=True)
        else:
            st.info("Click 'Run Benchmark Suite' to execute experiments and render charts.")

    st.markdown("---")
    st.subheader("Theoretical vs. Empirical Complexity Matrix")
    matrix_data = [
        {"Algorithm": "Naïve String Matching", "Best Case Time": "O(n)", "Average Case Time": "O(n + m)", "Worst Case Time": "O((n - m + 1) * m)", "Space Complexity": "O(1)", "Empirical Behavior": "Fast on random text, collapses on repetitive/adversarial text."},
        {"Algorithm": "Rabin-Karp", "Best Case Time": "O(n + m)", "Average Case Time": "O(n + m)", "Worst Case Time": "O(n * m)", "Space Complexity": "O(1)", "Empirical Behavior": "Rolling hash makes window shifts O(1); performance stable until collisions occur."},
        {"Algorithm": "Knuth-Morris-Pratt (KMP)", "Best Case Time": "O(n)", "Average Case Time": "O(n + m)", "Worst Case Time": "O(n + m)", "Space Complexity": "O(m) for LPS", "Empirical Behavior": "Strict linear guarantee under all inputs; zero backtracking in text."}
    ]
    st.dataframe(pd.DataFrame(matrix_data), use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 3: ALGORITHM DEEP DIVE & INTERACTIVE LPS
# ==============================================================================
with tabs[2]:
    st.markdown('<div class="main-title">Algorithmic Theory & Interactive LPS Tool</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Mathematical derivations and step-by-step prefix function analysis</div>', unsafe_allow_html=True)

    st.subheader("Interactive KMP Longest Prefix Suffix (LPS) Calculator")
    custom_pattern = st.text_input("Enter Pattern String to calculate LPS table:", value="ABABCABAB")
    if custom_pattern:
        kmp = KMPMatcher()
        lps = kmp.compute_lps(custom_pattern)

        lps_display = []
        for i, char in enumerate(custom_pattern):
            lps_display.append({
                "Index (i)": i,
                "Character": char,
                "Prefix pattern[0..i]": custom_pattern[:i+1],
                "LPS[i] Value": lps[i]
            })
        st.dataframe(pd.DataFrame(lps_display), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown(r"""
    ### Mathematical Foundations of Implemented Algorithms

    #### 1. Naïve Pattern Matching
    The baseline brute-force approach tests all potential alignments $s \in \{0, 1, \dots, n-m\}$:
    $$P[0 \dots m-1] \stackrel{?}{=} T[s \dots s+m-1]$$
    - **Worst Case**: Occurs when text is $A^n$ and pattern is $A^{m-1}B$. At each shift position $s$, the inner loop executes $m$ character comparisons before failing at the final character. Total operations:
      $$\sum_{s=0}^{n-m} m = (n - m + 1) \cdot m = \Theta(n \cdot m)$$

    #### 2. Rabin-Karp Algorithm (Rolling Hash)
    Treats strings as numbers in base $d = 256$ modulo a large prime $q = 1{,}000{,}000{,}007$:
    $$H(P) = \left(\sum_{k=0}^{m-1} P[k] \cdot d^{m - 1 - k}\right) \pmod q$$
    Rolling update in $O(1)$:
    $$H(T[s+1 \dots s+m]) = \left(d \cdot (H(T[s \dots s+m-1]) - T[s] \cdot h) + T[s+m]\right) \pmod q$$
    where $h \equiv d^{m-1} \pmod q$.

    #### 3. Knuth-Morris-Pratt (KMP) Algorithm
    Precomputes the prefix function $\pi[q]$ (LPS array) representing the length of the longest proper prefix of $P$ that is also a suffix of $P_q$:
    $$\pi[q] = \max \{ k : k < q \text{ and } P_k \sqsupset P_q \}$$
    - Text pointer $i$ strictly increases from $0$ to $n-1$.
    - Pattern pointer $j$ shifts using $\pi[j-1]$ without backtracking $i$.
    - Total running time is bound deterministically by $O(n + m)$.
    """)
