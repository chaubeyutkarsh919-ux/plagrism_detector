"""
Text preprocessing and tokenization utility for plagiarism detection.
"""

import re
import string
from dataclasses import dataclass
from typing import List, Tuple, Set


# Built-in lightweight English stop words to avoid external dependencies
COMMON_STOP_WORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}


@dataclass
class TokenSpan:
    """Represents a token and its exact character span in the original text."""
    token: str
    start_char: int
    end_char: int


class TextPreprocessor:
    """
    Handles text normalization, tokenization, and offset tracking.
    """

    def __init__(
        self,
        to_lowercase: bool = True,
        remove_punctuation: bool = False,
        remove_stopwords: bool = False,
        normalize_whitespace: bool = True
    ):
        self.to_lowercase = to_lowercase
        self.remove_punctuation = remove_punctuation
        self.remove_stopwords = remove_stopwords
        self.normalize_whitespace = normalize_whitespace

    def clean_text(self, text: str) -> str:
        """Applies basic text cleaning."""
        cleaned = text
        if self.to_lowercase:
            cleaned = cleaned.lower()
        if self.remove_punctuation:
            cleaned = cleaned.translate(str.maketrans("", "", string.punctuation))
        if self.normalize_whitespace:
            cleaned = " ".join(cleaned.split())
        return cleaned

    def extract_word_spans(self, text: str) -> List[TokenSpan]:
        """
        Tokenizes text into words while recording each word's start and end
        character index in the raw text.
        """
        spans = []
        # Match words or alphanumeric sequences
        pattern = re.compile(r'\b\w+\b')
        for match in pattern.finditer(text):
            word = match.group()
            token = word.lower() if self.to_lowercase else word
            if self.remove_stopwords and token.lower() in COMMON_STOP_WORDS:
                continue
            spans.append(TokenSpan(
                token=token,
                start_char=match.start(),
                end_char=match.end()
            ))
        return spans

    def generate_word_k_grams(
        self,
        text: str,
        k: int = 5
    ) -> List[Tuple[str, int, int]]:
        """
        Generates k-word shingles along with their start and end character positions in the original text.

        Returns:
            List of (shingle_string, start_char, end_char)
        """
        word_spans = self.extract_word_spans(text)
        if len(word_spans) < k:
            # Fallback to single span or full text if smaller than k
            if word_spans:
                shingle = " ".join(ws.token for ws in word_spans)
                return [(shingle, word_spans[0].start_char, word_spans[-1].end_char)]
            return []

        k_grams = []
        for i in range(len(word_spans) - k + 1):
            shingle = " ".join(ws.token for ws in word_spans[i : i + k])
            start_char = word_spans[i].start_char
            end_char = word_spans[i + k - 1].end_char
            k_grams.append((shingle, start_char, end_char))
        return k_grams

    def generate_char_k_grams(
        self,
        text: str,
        k: int = 25
    ) -> List[Tuple[str, int, int]]:
        """
        Generates character-level k-grams.
        Returns:
            List of (shingle_string, start_char, end_char)
        """
        if len(text) < k:
            return [(text, 0, len(text))] if text else []
        return [(text[i : i + k], i, i + k) for i in range(len(text) - k + 1)]
