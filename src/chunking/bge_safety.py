"""
BGE Tokenizer Safety Guard Module
=================================
Financial Document Intelligence & Analysis System (Stage 2/3 Safety Extension)

Provides authoritative model-input length validation and recursive structural
splitting using BAAI/bge-base-en-v1.5 tokenizer to strictly prevent any chunk
from approaching or exceeding the 512-token model limit (safety limit: 500 tokens).

Preserves structural boundaries (paragraphs -> lines -> financial sentences -> words -> tokens),
financial numerical content, and full provenance metadata.
"""

from typing import List, Tuple, Optional
import re

try:
    from transformers import AutoTokenizer, PreTrainedTokenizerFast, PreTrainedTokenizer
except ImportError:
    AutoTokenizer = None
    PreTrainedTokenizerFast = None
    PreTrainedTokenizer = None

try:
    from chunking.recursive_splitter import split_sentences_financial
except ImportError:
    from src.chunking.recursive_splitter import split_sentences_financial


_DEFAULT_BGE_MODEL = "BAAI/bge-base-en-v1.5"
_DEFAULT_SAFETY_LIMIT = 500
_CACHED_TOKENIZERS = {}


def get_bge_tokenizer(model_name: str = _DEFAULT_BGE_MODEL):
    """
    Get or load cached HuggingFace tokenizer for BAAI/bge-base-en-v1.5.
    """
    global _CACHED_TOKENIZERS
    if model_name not in _CACHED_TOKENIZERS:
        if AutoTokenizer is None:
            raise ImportError("transformers library is required to load BGE tokenizer.")
        _CACHED_TOKENIZERS[model_name] = AutoTokenizer.from_pretrained(model_name)
    return _CACHED_TOKENIZERS[model_name]


def count_bge_tokens(text: str, tokenizer=None) -> int:
    """
    Authoritative count of BGE input tokens including model special tokens ([CLS], [SEP]).

    Args:
        text: Input string.
        tokenizer: Optional pre-loaded BGE tokenizer.

    Returns:
        Exact integer count of tokens as presented to the BGE transformer model.
    """
    if not text or not text.strip():
        return 0
    tok = tokenizer or get_bge_tokenizer()
    return len(tok.encode(text, add_special_tokens=True, truncation=False))


def split_at_balanced_token_boundary(
    items: List[str],
    joiner: str,
    tokenizer=None
) -> Tuple[str, str]:
    """
    Split a sequence of items at the cumulative token midpoint to balance both halves.
    Prevents creating tiny trailing or leading fragments while preserving item boundaries.
    """
    if not items:
        return "", ""
    if len(items) == 1:
        return items[0].strip(), ""

    tok = tokenizer or get_bge_tokenizer()
    item_tokens = [count_bge_tokens(it, tok) for it in items]
    total_tokens = sum(item_tokens)
    target = total_tokens / 2.0

    cum = 0
    best_split = 1
    min_diff = float("inf")

    for idx, t in enumerate(item_tokens[:-1], start=1):
        cum += t
        diff = abs(cum - target)
        if diff < min_diff:
            min_diff = diff
            best_split = idx

    part1 = joiner.join(items[:best_split]).strip()
    part2 = joiner.join(items[best_split:]).strip()
    return part1, part2


def recursive_bge_split(
    text: str,
    max_tokens: int = _DEFAULT_SAFETY_LIMIT,
    tokenizer=None
) -> List[str]:
    """
    Recursively split text so that every resulting piece has <= max_tokens BGE tokens.

    Structural boundary hierarchy:
    1. Paragraph boundaries (\\n\\n)
    2. Line / row boundaries (\\n)
    3. Financial sentence boundaries (split_sentences_financial)
    4. Word boundaries (" ")
    5. Token fallback (model subword tokens)

    Args:
        text: Text to split.
        max_tokens: Maximum BGE token threshold (default: 500).
        tokenizer: Optional BGE tokenizer.

    Returns:
        List of safe text chunks, each strictly <= max_tokens.
    """
    if not text or not text.strip():
        return []

    tok = tokenizer or get_bge_tokenizer()
    tokens = count_bge_tokens(text, tok)

    if tokens <= max_tokens:
        return [text.strip()]

    # 1. Paragraph boundary (\n\n)
    if "\n\n" in text:
        paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        if len(paras) > 1:
            p1, p2 = split_at_balanced_token_boundary(paras, "\n\n", tok)
            if p1 and p2:
                return (
                    recursive_bge_split(p1, max_tokens, tok)
                    + recursive_bge_split(p2, max_tokens, tok)
                )

    # 2. Line boundary (\n)
    if "\n" in text:
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        if len(lines) > 1:
            p1, p2 = split_at_balanced_token_boundary(lines, "\n", tok)
            if p1 and p2:
                return (
                    recursive_bge_split(p1, max_tokens, tok)
                    + recursive_bge_split(p2, max_tokens, tok)
                )

    # 3. Financial sentence boundary
    sentences = split_sentences_financial(text)
    if len(sentences) > 1:
        p1, p2 = split_at_balanced_token_boundary(sentences, " ", tok)
        if p1 and p2:
            return (
                recursive_bge_split(p1, max_tokens, tok)
                + recursive_bge_split(p2, max_tokens, tok)
            )

    # 4. Word boundary
    words = [w for w in text.split(" ") if w]
    if len(words) > 1:
        p1, p2 = split_at_balanced_token_boundary(words, " ", tok)
        if p1 and p2:
            return (
                recursive_bge_split(p1, max_tokens, tok)
                + recursive_bge_split(p2, max_tokens, tok)
            )

    # 5. Token fallback
    token_ids = tok.encode(text, add_special_tokens=False)
    if len(token_ids) > 1:
        mid = max(1, min(len(token_ids) // 2, len(token_ids) - 1))
        p1 = tok.decode(token_ids[:mid], skip_special_tokens=True).strip()
        p2 = tok.decode(token_ids[mid:], skip_special_tokens=True).strip()
        if p1 and p2:
            return (
                recursive_bge_split(p1, max_tokens, tok)
                + recursive_bge_split(p2, max_tokens, tok)
            )
        elif p1:
            return [p1]
        elif p2:
            return [p2]

    # If completely indivisible single token/char
    return [text.strip()]


def merge_safe_siblings(
    pieces: List[str],
    max_tokens: int = _DEFAULT_SAFETY_LIMIT,
    tokenizer=None
) -> List[str]:
    """
    Merge adjacent sibling pieces if their combined token count stays <= max_tokens.
    Prevents unnecessary tiny fragments while strictly enforcing the safety limit.
    """
    if len(pieces) <= 1:
        return pieces

    tok = tokenizer or get_bge_tokenizer()
    merged = []
    for piece in pieces:
        p = piece.strip()
        if not p:
            continue
        if merged:
            candidate = merged[-1] + "\n\n" + p
            if count_bge_tokens(candidate, tok) <= max_tokens:
                merged[-1] = candidate
                continue
        merged.append(p)

    return merged
