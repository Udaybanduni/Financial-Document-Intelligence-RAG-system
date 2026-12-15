"""
Structure-Aware Recursive Text Splitter
======================================
Financial Document Intelligence & Analysis System (Stage 2: Chunking)

Splits financial text hierarchically preserving structural units:
1. Paragraph boundaries (\\n\\n)
2. Line / Table-row boundaries (\\n)
3. Financial sentence boundaries (defensive against numbers, currencies, percentages, abbreviations)
4. Word boundaries (" ")
5. Character boundaries ("")
"""

import re
from typing import List, Optional
try:
    from chunking.tokenizer import FinancialTokenizer, get_tokenizer
except ImportError:
    from src.chunking.tokenizer import FinancialTokenizer, get_tokenizer


# Common corporate and financial abbreviations that should not trigger false sentence splits
FINANCIAL_ABBREVIATIONS = {
    "inc", "corp", "co", "ltd", "llc", "llp", "plc", "sa",
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "vs", "viz", "no", "nos", "mr", "mrs", "ms", "dr",
    "approx", "dept", "vol", "vols", "sec", "div", "est",
    "e.g", "i.e", "et", "al", "etc",
    "u.s", "u.k", "e.u", "item", "note"
}


def split_sentences_financial(text: str) -> List[str]:
    """
    Split text into sentences while rigorously preserving financial context:
    - Does not split decimals (e.g., "$1,250.50", "14.2%")
    - Does not split abbreviations (e.g., "Apple Inc.", "Jan. 15, 2024", "U.S.")
    - Does not split item/note references (e.g., "Item 1.", "Note 2.")
    - Does not split initials (e.g., "John D. Rockefeller")
    """
    if not text or not text.strip():
        return []

    # Pattern looks for period/exclamation/question followed by space and capital letter, quote, or dollar sign
    candidate_splits = list(re.finditer(r'([.!?]+)(\s+)(?=[A-Z0-9\$\(\"\'])', text))
    if not candidate_splits:
        return [text.strip()]

    sentences = []
    start_idx = 0

    for match in candidate_splits:
        punct = match.group(1)
        punct_pos = match.start(1)
        split_point = match.end()

        # Check token immediately preceding the punctuation
        preceding_text = text[start_idx:punct_pos].strip()
        last_word_match = re.search(r'([A-Za-z0-9\.\-]+)$', preceding_text)

        if last_word_match:
            last_word = last_word_match.group(1).lower().rstrip('.')
            
            # 1. Skip if preceding word is a known abbreviation
            if last_word in FINANCIAL_ABBREVIATIONS:
                continue

            # 2. Skip if single letter initial (e.g. "A.")
            if len(last_word) == 1 and last_word.isalpha():
                continue

            # 3. Skip if digit preceded and digit succeeded (decimal number like 12.5)
            if re.search(r'\d$', preceding_text):
                following_char = text[match.end():match.end() + 1]
                if following_char.isdigit():
                    continue

        # Valid sentence split
        sentence = text[start_idx:match.start(2)].strip()
        if sentence:
            sentences.append(sentence)
        start_idx = match.end()

    # Append remaining trailing text
    remainder = text[start_idx:].strip()
    if remainder:
        sentences.append(remainder)

    return sentences if sentences else [text.strip()]


def recursive_split_text(
    text: str,
    max_tokens: int,
    tokenizer: Optional[FinancialTokenizer] = None,
    separators: Optional[List[str]] = None
) -> List[str]:
    """
    Recursively split text into segments each having <= max_tokens.
    Preserves structural integrity by applying separators in prioritized order:
    ["\\n\\n", "\\n", "SENTENCE", " ", ""]
    """
    if not text or not text.strip():
        return []

    tok = tokenizer or get_tokenizer()
    seps = separators if separators is not None else ["\n\n", "\n", "SENTENCE", " ", ""]

    total_tokens = tok.count_tokens(text)
    if total_tokens <= max_tokens:
        return [text.strip()]

    # Find the first separator that works
    for sep_idx, sep in enumerate(seps):
        if sep == "SENTENCE":
            splits = split_sentences_financial(text)
            if len(splits) > 1:
                result = []
                for s in splits:
                    if tok.count_tokens(s) <= max_tokens:
                        result.append(s)
                    else:
                        result.extend(
                            recursive_split_text(s, max_tokens, tok, seps[sep_idx + 1:])
                        )
                return [r for r in result if r.strip()]

        elif sep == "":
            # Character-level / token-level hard cut fallback
            # When an indivisible string exceeds max_tokens, decode in max_tokens slices
            token_ids = tok.encode(text)
            slices = []
            for i in range(0, len(token_ids), max_tokens):
                slice_ids = token_ids[i:i + max_tokens]
                slice_text = tok.decode(slice_ids).strip()
                if slice_text:
                    slices.append(slice_text)
            return slices

        else:
            if sep in text:
                splits = [s.strip() for s in text.split(sep) if s.strip()]
                if len(splits) > 1:
                    result = []
                    for s in splits:
                        if tok.count_tokens(s) <= max_tokens:
                            result.append(s)
                        else:
                            result.extend(
                                recursive_split_text(s, max_tokens, tok, seps[sep_idx + 1:])
                            )
                    return [r for r in result if r.strip()]

    # If no separator was able to split it, hard cut via tokenizer
    token_ids = tok.encode(text)
    slices = []
    for i in range(0, len(token_ids), max_tokens):
        slice_ids = token_ids[i:i + max_tokens]
        slice_text = tok.decode(slice_ids).strip()
        if slice_text:
            slices.append(slice_text)
    return slices
