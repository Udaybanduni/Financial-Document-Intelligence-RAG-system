"""
Financial BM25 Tokenizer
========================
Specialized tokenization engine for financial information retrieval.
Preserves high-value numerical and domain-specific structures:
  - Currencies: $352,583, $1.2B, $45.6M
  - Percentages: 15.5%, -3.2%, 0.45%
  - Accounting Negatives: (765), $(1,234.56), (0.45)
  - SEC Identifiers: 10-K, Form 10-K, Item 1A, Note 3
  - Fiscal Periods: FY2024, 2023, Q1, Q4
  - Hyphenated compound terms: cloud-native, year-over-year, deep-learning
"""

import re
from typing import List, Set

# Standard stop words that carry no semantic retrieval value
DEFAULT_STOP_WORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
    "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down",
    "during", "each", "few", "for", "from", "further", "had", "hadn't", "has",
    "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's",
    "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it",
    "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
    "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other",
    "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shan't",
    "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then",
    "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "wasn't", "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what",
    "what's", "when", "when's", "where", "where's", "which", "while", "who", "who's",
    "whom", "why", "why's", "with", "won't", "would", "wouldn't", "you", "you'd",
    "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves"
}

# Master financial token extraction regular expression
FINANCIAL_TOKEN_REGEX = re.compile(
    r"\(\s*\$?\s*\d+(?:,\d{3})*(?:\.\d+)?[kKmMbBtT]?\s*\)"   # Accounting negative: (765), $(1,234.56)
    r"|\$\s*\d+(?:,\d{3})*(?:\.\d+)?[kKmMbBtT]?"              # Currency: $352,583, $1.2B
    r"|[-+]?\d+(?:\.\d+)?%"                                   # Percentage: 15.5%, -2.1%
    r"|\b(?:Item|Note)\s+\d+[A-Za-z]?\b"                      # SEC Item/Note: Item 1A, Note 3
    r"|\b(?:Form\s+)?10-[KQ]\b"                               # SEC Filing: 10-K, Form 10-K
    r"|\bFY\s*20[12]\d\b"                                     # Fiscal year: FY2024, FY 2023
    r"|\b[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)+\b"                    # Hyphenated terms: cloud-native, year-over-year
    r"|\b[a-zA-Z0-9_]+\b",                                    # Regular alphanumeric words & figures
    re.IGNORECASE
)


class FinancialBM25Tokenizer:
    """
    Tokenizer designed to preserve financial figures and structures for BM25 indexing.
    """

    def __init__(self, remove_stopwords: bool = True, custom_stopwords: Set[str] = None):
        self.remove_stopwords = remove_stopwords
        self.stopwords = custom_stopwords if custom_stopwords is not None else DEFAULT_STOP_WORDS

    def normalize_token(self, token: str) -> str:
        """
        Normalize internal whitespace of complex tokens while preserving financial formatting.
        Examples:
            '$( 1,234 )' -> '$(1,234)'
            '$ 352,583'  -> '$352,583'
            'Note   1'   -> 'note 1'
            'Form 10-K'  -> '10-k'
        """
        # Collapse internal whitespace
        t = re.sub(r"\s+", " ", token).strip()

        # Normalize currency whitespace: '$ 100' -> '$100'
        if t.startswith("$ ") or t.startswith("$  "):
            t = "$" + t[1:].strip()

        # Normalize accounting negative: '( $ 100 )' -> '$(100)' or '(100)'
        if t.startswith("(") and t.endswith(")"):
            inner = t[1:-1].strip()
            if inner.startswith("$"):
                inner = "$" + inner[1:].strip()
            t = f"({inner})"

        # Normalize SEC Form 10-K / 10-Q to canonical 10-k / 10-q
        t_lower = t.lower()
        if "10-k" in t_lower:
            return "10-k"
        if "10-q" in t_lower:
            return "10-q"

        # Normalize SEC Note/Item: 'Note 1' -> 'note 1'
        if t_lower.startswith("note ") or t_lower.startswith("item "):
            return t_lower

        return t_lower

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into a list of normalized tokens.
        Preserves numbers, currencies, percentages, and financial identifiers.
        """
        if not text:
            return []

        raw_tokens = FINANCIAL_TOKEN_REGEX.findall(text)
        tokens: List[str] = []

        for raw in raw_tokens:
            norm = self.normalize_token(raw)
            if not norm:
                continue

            # Check stopwords for alphabetic-only tokens
            if self.remove_stopwords and norm in self.stopwords and norm.isalpha():
                continue

            tokens.append(norm)

        return tokens


def tokenize_financial_text(text: str) -> List[str]:
    """Convenience functional interface."""
    tokenizer = FinancialBM25Tokenizer()
    return tokenizer.tokenize(text)
