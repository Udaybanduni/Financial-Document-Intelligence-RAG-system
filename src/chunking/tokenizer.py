"""
Tokenizer Module
================
Financial Document Intelligence & Analysis System (Stage 2: Chunking)

Provides robust Byte-Pair Encoding (BPE) tokenization utilizing tiktoken
for precise token accounting, matching target embedding models and LLMs.
"""

from typing import List, Optional
import functools


class FinancialTokenizer:
    """
    Tokenizer wrapper for counting, encoding, and decoding text tokens.
    Uses tiktoken cl100k_base (or specified encoding) with defensive
    handling of special tokens and caching for maximum throughput.
    """

    def __init__(self, encoding_name: str = "cl100k_base"):
        self.encoding_name = encoding_name
        self._encoding = self._load_encoding(encoding_name)

    @staticmethod
    @functools.lru_cache(maxsize=4)
    def _load_encoding(name: str):
        try:
            import tiktoken
            return tiktoken.get_encoding(name)
        except Exception as e:
            raise ImportError(
                f"Failed to load tiktoken encoding '{name}'. "
                f"Ensure tiktoken is installed (`pip install tiktoken`). Error: {e}"
            )

    def count_tokens(self, text: str) -> int:
        """
        Return exact token count for the given text.
        Treats special tokens as plain text to prevent encoding crashes.
        """
        if not text:
            return 0
        return len(self._encoding.encode(text, disallowed_special=()))

    def encode(self, text: str) -> List[int]:
        """Encode text to token ID integers."""
        if not text:
            return []
        return self._encoding.encode(text, disallowed_special=())

    def decode(self, token_ids: List[int]) -> str:
        """Decode token ID integers back to a string."""
        if not token_ids:
            return ""
        return self._encoding.decode(token_ids)

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text to at most max_tokens without breaking token boundaries."""
        tokens = self.encode(text)
        if len(tokens) <= max_tokens:
            return text
        return self.decode(tokens[:max_tokens])


# Global cached singleton instance for default encoding
_DEFAULT_TOKENIZER: Optional[FinancialTokenizer] = None


def get_tokenizer(encoding_name: str = "cl100k_base") -> FinancialTokenizer:
    """Obtain or cache a FinancialTokenizer instance."""
    global _DEFAULT_TOKENIZER
    if _DEFAULT_TOKENIZER is None or _DEFAULT_TOKENIZER.encoding_name != encoding_name:
        _DEFAULT_TOKENIZER = FinancialTokenizer(encoding_name)
    return _DEFAULT_TOKENIZER


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Utility function to count tokens in text."""
    return get_tokenizer(encoding_name).count_tokens(text)
