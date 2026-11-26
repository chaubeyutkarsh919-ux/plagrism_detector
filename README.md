# Plagiarism Detection System Using String Matching Algorithms
**Design and Analysis of Algorithms (DAA) — Capstone Project 6**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)

A high-performance, mathematically rigorous plagiarism detection system built from first principles using three classical string matching algorithms:
1. **Naïve (Brute-Force) String Matching**
2. **Rabin-Karp Algorithm (Polynomial Rolling Hash)**
3. **Knuth-Morris-Pratt (KMP) Algorithm (Prefix Function / LPS)**

---

## 📖 Table of Contents
- [Executive Overview](#executive-overview)
- [Algorithmic Principles & Complexity](#algorithmic-principles--complexity)
- [Plagiarism Detection Architecture](#plagiarism-detection-architecture)
- [Project Directory Structure](#project-directory-structure)
- [Installation & Setup](#installation--setup)
- [Usage: Command-Line Interface (CLI)](#usage-command-line-interface-cli)
- [Usage: Interactive Streamlit Web App](#usage-interactive-streamlit-web-app)
- [Empirical Benchmarking & Findings](#empirical-benchmarking--findings)
- [Unit Testing & Verification](#unit-testing--verification)
- [License](#license)

---

## 🎯 Executive Overview

Plagiarism detection systems are fundamental to academic integrity, software IP protection, and content originality verification. This project addresses the core challenge of identifying duplicate or disguised patterns between two text documents by implementing, analyzing, and benchmarking three fundamental string matching paradigms.

The system features:
- **Zero-Dependency Core**: All matching algorithms and tokenization logic are implemented entirely from first principles in standard Python.
- **Configurable K-Gram Shingling**: Word-level and character-level sliding window tokenization with stopword filtering and case normalization.
- **Continuous Interval Merging**: Adjacent and overlapping matching shingles are automatically merged into cohesive, highlighted plagiarized blocks with character spans.
- **Multi-Metric Scoring**: Computes Plagiarism Coverage Percentage, Jaccard Similarity Index, and Containment Score.
- **Empirical Benchmarking Suite**: Generates high-resolution graphical analyses comparing execution time and character comparisons across document size ($n$), pattern length ($m$), and adversarial worst-case inputs.
- **Dual Interface**: A feature-complete CLI and an interactive Streamlit web dashboard.

---

## ⚡ Algorithmic Principles & Complexity

| Algorithm | Preprocessing Time | Matching Time (Best/Avg) | Matching Time (Worst Case) | Space Complexity | Description & Mechanism |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Naïve Matcher** | $\Theta(1)$ | $O(n)$ | $O((n - m + 1) \cdot m)$ | $O(1)$ | Brute-force sliding window comparing character-by-character. Severe performance collapse on repetitive inputs. |
| **Rabin-Karp** | $O(m)$ | $O(n + m)$ | $O(n \cdot m)$ | $O(1)$ | Polynomial rolling hash using Horner's rule ($d=256, q=10^9+7$). $O(1)$ window transitions; worst case occurs on high collision rates. |
| **Knuth-Morris-Pratt (KMP)** | $O(m)$ | $O(n + m)$ | $O(n + m)$ | $O(m)$ (LPS Table) | Computes Longest Prefix Suffix ($\pi$) table. Eliminates text pointer backtracking, guaranteeing strict linear runtime. |

### Mathematical Formulations

#### 1. Rabin-Karp Rolling Hash
For pattern $P$ of length $m$, alphabet radix $d$, and prime modulus $q$:
$$H(P) = \left( \sum_{i=0}^{m-1} P[i] \cdot d^{m-1-i} \right) \pmod q$$
Window update from text index $s$ to $s+1$ in $O(1)$:
$$H(T[s+1 \dots s+m]) = \left( d \cdot (H(T[s \dots s+m-1]) - T[s] \cdot h) + T[s+m] \right) \pmod q$$
where $h = d^{m-1} \pmod q$.

#### 2. KMP Prefix Function ($\pi$ / LPS Array)
The LPS array stores the length of the longest proper prefix of $P[0 \dots i]$ that is also a suffix:
$$\pi[i] = \max \{ k : k < i+1 \text{ and } P[0 \dots k-1] \text{ is a suffix of } P[0 \dots i] \}$$
When mismatch occurs at character $j$, the pattern pointer safely resets to $\pi[j-1]$ without rewinding the text pointer $i$.

---

## 🏗️ Plagiarism Detection Architecture

```
Raw Documents (Doc 1 & Doc 2)
              │
              ▼
   [ TextPreprocessor ] ─────── Normalization (lowercase, punctuation, whitespace)
              │
              ▼
    [ K-Gram Generator ] ────── Sliding window tokenization (words or chars)
              │
              ▼
 [ String Matching Engine ] ─── Search Doc 2 using Naïve, Rabin-Karp, or KMP
              │
              ▼
 [ Interval Merging Logic ] ─── Consolidate adjacent/overlapping k-gram hits
              │
              ▼
  [ Metrics & Visualizer ] ──── Plagiarism %, Jaccard Index, Side-by-side diff
```

---

## 📁 Project Directory Structure

```
daa_capstone/
├── app.py                      # Interactive Streamlit Web Application
├── cli.py                      # Full-featured Command-Line Interface
├── requirements.txt            # Python dependencies
├── README.md                   # System documentation & overview
├── PROJECT_REPORT.md           # Formal academic capstone report
├── sample_docs/                # Curated benchmark documents
│   ├── original_document.txt   # Reference source text
│   ├── plagiarized_verbatim.txt# Verbatim plagiarized document (>60% similarity)
│   ├── plagiarized_partial.txt # Moderately modified document (~28% similarity)
│   └── unrelated_document.txt  # Completely unrelated topic (0% similarity)
├── src/
│   ├── algorithms/             # Exact string matching algorithms
│   │   ├── base.py             # BasePatternMatcher & SearchResult dataclasses
│   │   ├── naive.py            # Naïve String Matching implementation
│   │   ├── rabin_karp.py       # Rabin-Karp with Horner's rule & rolling hash
│   │   └── kmp.py              # Knuth-Morris-Pratt with LPS table
│   ├── detector/               # Plagiarism detection engine
│   │   ├── preprocessor.py     # Tokenization, cleaning & offset tracking
│   │   └── plagiarism_engine.py# K-gram shingling, interval merging, scoring
│   └── benchmark/              # Empirical benchmarking suite
│       ├── benchmark_runner.py # Systematic experiments (n, m, worst-case)
│       └── plotter.py          # Publication-quality chart rendering
├── tests/                      # Unit test suite (unittest)
│   ├── test_algorithms.py      # Algorithmic correctness & fuzz testing
│   └── test_plagiarism_engine.py# Pipeline & interval merging tests
└── results/                    # Benchmark outputs
    ├── data/                   # metrics.csv and metrics.json
    └── plots/                  # Generated PNG charts & summary dashboard
```

---

## 🚀 Installation & Setup

1. **Clone or Navigate to the Repository**:
   ```bash
   cd daa_capstone
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 💻 Usage: Command-Line Interface (CLI)

### 1. Run Automated Demonstration
```bash
python3 cli.py demo
```

### 2. Detect Plagiarism Between Two Files
```bash
python3 cli.py detect \
  --doc1 sample_docs/plagiarized_partial.txt \
  --doc2 sample_docs/original_document.txt \
  --algo all \
  -k 5 \
  --type word
```

### 3. Run Benchmark Suite & Generate Charts
```bash
python3 cli.py benchmark
```

---

## 🌐 Usage: Interactive Streamlit Web App

Launch the interactive web application:
```bash
streamlit run app.py
```

### Web Features:
- **Preset Scenarios**: Load Verbatim, Partial, or Unrelated sample documents with one click.
- **Custom Input**: Paste or upload your own text documents.
- **Live Algorithm Switcher**: Run Naïve, Rabin-Karp, KMP, or compare all three simultaneously.
- **Side-by-Side Visual Diff**: Color-coded highlights (Orange for Doc 1, Green for Doc 2).
- **Interactive LPS Explorer**: Enter any pattern to view its step-by-step LPS table calculation.
- **Integrated Benchmark Dashboard**: View performance curves and run live empirical benchmarks.

---

## 🧪 Unit Testing & Verification

Run the comprehensive unit test suite:
```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

All 16 unit tests test edge cases (empty strings, single characters, repeated characters, pattern longer than text) and fuzz test 50 random strings to guarantee mathematical parity between Naïve, Rabin-Karp, and KMP.
