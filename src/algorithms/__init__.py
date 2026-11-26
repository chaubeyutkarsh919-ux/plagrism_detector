"""
String Matching Algorithms Module.
Exposes Naive, Rabin-Karp, and KMP string matching implementations.
"""

from src.algorithms.base import BasePatternMatcher, SearchResult
from src.algorithms.naive import NaiveMatcher
from src.algorithms.rabin_karp import RabinKarpMatcher
from src.algorithms.kmp import KMPMatcher

__all__ = [
    "BasePatternMatcher",
    "SearchResult",
    "NaiveMatcher",
    "RabinKarpMatcher",
    "KMPMatcher",
]
