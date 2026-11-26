"""
Plagiarism detection module initialization.
"""

from src.detector.preprocessor import TextPreprocessor, TokenSpan
from src.detector.plagiarism_engine import (
    PlagiarismDetector,
    PlagiarismMatch,
    PlagiarismReport,
    AlgorithmComparisonReport
)

__all__ = [
    "TextPreprocessor",
    "TokenSpan",
    "PlagiarismDetector",
    "PlagiarismMatch",
    "PlagiarismReport",
    "AlgorithmComparisonReport",
]
