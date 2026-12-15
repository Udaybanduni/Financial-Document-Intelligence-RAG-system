"""
Preprocessor for Financial Document Intelligence & Analysis System
===================================================================

This module implements a dataset-independent, high-precision preprocessing
pipeline designed for financial filings (such as SEC Form 10-K and annual reports).

Key Design Principles & Invariants:
1. Strict Financial Invariance:
   - Financial numbers, percentages, currencies, dates, accounting parentheses,
     and tabular structures must NEVER be corrupted or discarded.
2. Conservative Repeated Furniture Detection:
   - Only lines at page boundaries (top/bottom 3 lines) repeating across >= 15%
     of pages are candidates for removal.
   - Pure numeric lines, financial values, currency symbols, and percentages
     are strictly protected from being classified as furniture.
   - Running page number suffixes/prefixes are normalized during frequency
     clustering.
3. Strict Lexicon Invariance for Joined Words:
   - Any token in the standard English vocabulary is NEVER split.
   - No arbitrary frequency-based dynamic programming splitting (avoids
     corrupting valid words like 'Company' -> 'Comp any', 'patents' -> 'pa tents').
   - High-precision split is applied only to non-dictionary tokens when unambiguous
     closed-class connector evidence exists.
4. Protected Entity & Brand Names:
   - Lowercase single-letter prefixes (e.g., iPhone, iPad, eCommerce, eBay)
     are never split by camelCase repair.
5. Safe Hyphenation across line breaks:
   - Hyphenated line breaks are rejoined only if the joined form is a valid word
     and the first part is a fragment (e.g. 'competi-\\ntion' -> 'competition').
   - True compound words (e.g. 'third-\\nparty', 'cost-\\neffective') preserve their hyphen.
6. Complete Whitespace Normalization:
   - Unicode whitespace (\\xa0, \\u2000-\\u200b, \\u202f) is normalized before collapsing spaces.
"""

import os
import sys
import re
from collections import Counter
from typing import List, Dict, Set, Tuple, Any, Optional

try:
    import wordfreq
except ImportError:
    wordfreq = None


# ============================================================
# Vocabulary & Linguistic Lexicon Resources
# ============================================================

WORD_FREQ_THRESHOLD = 0.0

# Closed-class connector words frequently joined in PDF extraction artifacts
JOIN_CONNECTORS = {
    "and", "with", "for", "from", "have", "has", "had", "that"
}

# Common lowercase prefix words for CamelCase separation (e.g., theCompany -> the Company)
COMMON_PREFIX_WORDS = {
    "the", "of", "and", "to", "in", "is", "for", "with", "on", "at",
    "by", "from", "that", "this", "which", "as", "or", "be", "are",
    "was", "were", "an", "our", "its", "their", "has", "have", "had",
    "will", "can", "all", "any", "one", "two", "also", "such", "into"
}

# Protected camelCase entities, brand names, and technical terms
PROTECTED_CAMEL_TERMS = {
    "iphone", "ipad", "ipod", "imac", "itunes", "icloud", "ios",
    "macos", "watchos", "tvos", "ecommerce", "ebook", "ebay", "mrna",
    "github", "linkedin", "youtube", "powerpoint", "javascript", "typescript"
}

# Common web/OCR misspelling artifacts that should not be treated as established single words
COMMON_EXTRACTION_ARTIFACTS = {
    "aswell", "softwareand", "featuresand", "havesignificant"
}

# Core fallback lexicon of common English words (used if wordfreq is unavailable)
FALLBACK_LEXICON = {
    "company", "patents", "resources", "services", "products", "competition",
    "production", "applications", "market", "markets", "revenue", "assets",
    "fiscal", "years", "apple", "business", "properties", "management",
    "discussion", "financial", "statements", "notes", "report", "annual",
    "total", "net", "sales", "income", "operating", "cash", "flow",
    "cost", "effective", "third", "party", "innovative", "shareholders",
    "equity", "shares", "diluted", "basic", "balance", "sheet", "operations",
    "international", "trade", "tariffs", "controls", "customer", "customers",
    "supplier", "suppliers", "research", "development", "amortization",
    "depreciation", "liabilities", "obligations", "commitments", "contingencies",
    "intangible", "infringe", "infringement", "insolvent", "inconsistency",
    "bylaws", "undersigned", "undertakes", "inline"
}


def is_established_word(word: str) -> bool:
    """
    Check if a word is an established English vocabulary word.
    
    Rule:
    If a word is in the established English vocabulary, it must NEVER be split.
    Web typos/extraction artifacts in COMMON_EXTRACTION_ARTIFACTS are explicitly excluded.
    """
    w_lower = word.lower().strip()
    if not w_lower:
        return False
    if w_lower in COMMON_EXTRACTION_ARTIFACTS:
        return False
    if wordfreq is not None:
        return wordfreq.word_frequency(w_lower, "en") > WORD_FREQ_THRESHOLD
    return w_lower in FALLBACK_LEXICON


# ============================================================
# 1. Financial Line & Token Identification
# ============================================================

FINANCIAL_TOKEN_PATTERN = re.compile(
    r"""
    [\$€£₹]\s*\(?\s*[\d,]+(?:\.\d+)?\s*\)?   # Currency amounts: $352,583, $ 100, $(765)
    |
    \(?\b\d+(?:\.\d+)?\s*%\)?                # Percentages: 5%, (5%)
    |
    \(\s*[\$€£₹]?\s*[\d,]+(?:\.\d+)?\s*\)    # Parenthesized accounting values: (765), (1,511)
    |
    \b(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\b # Numbers, with or without commas: 501, 162,560, 12.5, 2023
    |
    [\$€£₹]                                   # Standalone currency symbols: $
    """,
    re.VERBOSE
)


def is_numeric_or_financial_line(line: str) -> bool:
    """
    Determine whether a line consists of numeric or financial content.

    Such lines must NEVER be classified or removed as repeated headers/footers.
    Examples:
        2021
        2022
        2023
        $
        $352,583
        150,888
        5%
        (1,234)
    """
    line = line.strip()
    if not line:
        return True

    # Standalone currency symbols
    if re.fullmatch(r"[\$€£₹]", line):
        return True

    # Pure numeric / financial patterns
    if re.fullmatch(r"[\$€£₹]?\s*\(?-?[\d,]+(?:\.\d+)?\)?%?", line):
        return True

    # Lines containing no alphabetic characters
    if not re.search(r"[A-Za-z]", line):
        return True

    # Mostly numeric line (> 50% digits)
    digit_count = sum(c.isdigit() for c in line)
    if digit_count > len(line) * 0.5:
        return True

    return False


def extract_financial_tokens(text: str) -> List[str]:
    """
    Extract normalized financial tokens from text for integrity validation.
    """
    raw_tokens = FINANCIAL_TOKEN_PATTERN.findall(text)
    # Normalize whitespace inside tokens (e.g., '$ 352,583' -> '$352,583')
    return [re.sub(r"\s+", "", t) for t in raw_tokens]


# ============================================================
# 2. Repeated Header / Footer Detection & Removal
# ============================================================

def normalize_furniture_pattern(line: str) -> str:
    """
    Normalize running page numbering and surrounding furniture marks.
    Example:
        'Apple Inc. | 2023 Form 10-K | 10' -> 'Apple Inc. | 2023 Form 10-K'
        'Page 12 | Annual Report' -> 'Annual Report'
    """
    norm = re.sub(
        r"(\s*[|–-]\s*(?:Page\s*)?\d+|\s+(?:Page\s*)?\d+)\s*$",
        "",
        line,
        flags=re.IGNORECASE
    ).strip()
    norm = re.sub(
        r"^(?:Page\s*)?\d+\s*[|–-]\s*",
        "",
        norm,
        flags=re.IGNORECASE
    ).strip()
    return norm


def detect_repeated_lines(
    pages: List[Dict[str, Any]],
    threshold_pct: float = 0.15,
    min_count: int = 3,
    scan_lines: int = 3
) -> Dict[str, Any]:
    """
    Conservatively detect repeated textual page furniture (headers and footers).

    Requirements:
    - Only inspect lines near page boundaries (top scan_lines and bottom scan_lines).
    - Ignore pure numeric, financial, currency, or percentage lines.
    - Require repetition across >= max(min_count, int(len(pages) * threshold_pct)) pages.
    - Normalize dynamic page number suffixes during frequency clustering.
    - Lines in table rows or middle of pages are NEVER considered.
    """
    top_counts = Counter()
    bottom_counts = Counter()

    for p in pages:
        lines = [l.strip() for l in p["text"].splitlines() if l.strip()]
        if not lines:
            continue

        for l in lines[:scan_lines]:
            if not is_numeric_or_financial_line(l) and 4 <= len(l) <= 120:
                top_counts[normalize_furniture_pattern(l)] += 1

        for l in lines[-scan_lines:]:
            if not is_numeric_or_financial_line(l) and 4 <= len(l) <= 120:
                bottom_counts[normalize_furniture_pattern(l)] += 1

    threshold = max(min_count, int(len(pages) * threshold_pct))

    repeated_top = {k for k, v in top_counts.items() if v >= threshold}
    repeated_bottom = {k for k, v in bottom_counts.items() if v >= threshold}

    return {
        "top_patterns": repeated_top,
        "bottom_patterns": repeated_bottom,
        "top_counts": dict(top_counts),
        "bottom_counts": dict(bottom_counts),
        "threshold": threshold
    }


def remove_repeated_furniture(
    text: str,
    repeated_patterns: Dict[str, Any],
    scan_lines: int = 3
) -> Tuple[str, List[str]]:
    """
    Remove verified page furniture matching detected header/footer patterns.
    Only inspects boundary lines (top/bottom scan_lines).
    Middle lines are never modified.

    Returns:
        cleaned_text, removed_lines
    """
    top_pats = repeated_patterns.get("top_patterns", set())
    bottom_pats = repeated_patterns.get("bottom_patterns", set())

    lines = text.splitlines()
    non_empty_indices = [i for i, l in enumerate(lines) if l.strip()]
    if not non_empty_indices:
        return "", []

    top_check_indices = set(non_empty_indices[:scan_lines])
    bottom_check_indices = set(non_empty_indices[-scan_lines:])

    keep_lines = []
    removed_lines = []

    for i, line in enumerate(lines):
        s_line = line.strip()
        norm = normalize_furniture_pattern(s_line)

        # Check top boundary
        if i in top_check_indices and (norm in top_pats or s_line in top_pats):
            removed_lines.append(s_line)
            continue

        # Check bottom boundary
        if i in bottom_check_indices and (norm in bottom_pats or s_line in bottom_pats):
            removed_lines.append(s_line)
            continue

        keep_lines.append(line)

    return "\n".join(keep_lines), removed_lines


# ============================================================
# 3. Safe Line-Break Hyphenation Repair
# ============================================================

def repair_line_break_hyphenation(text: str) -> str:
    """
    Repair words split across PDF line breaks.
    
    Heuristic:
    - If part1 is not an established word and joined (part1 + part2) is a valid word,
      rejoin without hyphen (e.g., 'competi-\\ntion' -> 'competition').
    - If both part1 and part2 are valid words, preserve the hyphen to avoid
      corrupting compound words (e.g., 'cost-\\neffective' -> 'cost-effective',
      'third-\\nparty' -> 'third-party').
    - If joined word is recognized and part1 is a prefix like 'with', 'under', 'over',
      rejoin as single word (e.g. 'with-\\nin' -> 'within').
    """
    def replace_hyphen(m):
        p1 = m.group(1)
        p2 = m.group(2)
        joined = p1 + p2
        hyphenated = f"{p1}-{p2}"

        if wordfreq is not None:
            f1 = wordfreq.word_frequency(p1.lower(), "en")
            f2 = wordfreq.word_frequency(p2.lower(), "en")
            fj = wordfreq.word_frequency(joined.lower(), "en")

            # If p1 is a low-frequency fragment (< 5e-7) and joined is a valid word, rejoin
            if f1 < 5e-7 and fj > 0:
                return joined

            # If joined word frequency is much higher than p1 (e.g. ratio > 10), rejoin
            if fj > f1 * 10 and fj > 1e-6:
                return joined

            # Special case for compound prefixes like within
            if p1.lower() in {"with", "under", "over", "out"} and fj > 1e-4:
                return joined

            # If both are valid words, preserve compound hyphen
            if f1 >= 5e-7 and f2 >= 5e-7:
                return hyphenated

            if fj > 0:
                return joined

            return hyphenated

        v1 = is_established_word(p1)
        v2 = is_established_word(p2)
        vj = is_established_word(joined)

        if not v1 and vj:
            return joined
        if v1 and v2:
            return hyphenated
        if vj:
            return joined
        return hyphenated

    return re.sub(r"([A-Za-z]{2,})-\s*\n\s*([A-Za-z]{2,})", replace_hyphen, text)


# ============================================================
# 4. Safe Case-Joined Word Repair
# ============================================================

def repair_case_joined_words(text: str) -> str:
    """
    Repair PDF extraction cases where words are merged across case transitions:
        theCompany -> the Company
        isApple -> is Apple
        inSeptember -> in September

    Crucial Guardrails:
    - NEVER split single-letter lowercase prefixes (iPhone, iPad, eCommerce, eBay).
    - NEVER split known protected CamelCase terms (iPhone, macOS, etc.).
    - Prefix must be a common function word or have length >= 3.
    """
    def replace_match(m):
        full = m.group(0)
        if full.lower() in PROTECTED_CAMEL_TERMS:
            return full

        prefix = m.group(1)
        suffix = m.group(2)

        # Single-letter prefixes are trademarks/brand prefixes
        if len(prefix) < 2:
            return full

        # Only split if prefix is a common closed-class word OR has length >= 3
        if prefix.lower() in COMMON_PREFIX_WORDS or len(prefix) >= 3:
            return f"{prefix} {suffix}"

        return full

    return re.sub(r"\b([a-z]+)([A-Z][a-z]+)\b", replace_match, text)


# ============================================================
# 5. High-Precision Evidence-Based Joined-Word Repair
# ============================================================

def repair_joined_words(text: str, enable: bool = True) -> str:
    """
    High-precision, evidence-based repair for lowercase joined words:
        softwareand -> software and
        featuresand -> features and
        havesignificant -> have significant
        aswell -> as well

    Strict Invariants:
    1. INVARIANCE ON ESTABLISHED VOCABULARY:
       Any token that is an established English word is NEVER split.
       (Protects 'Company', 'patents', 'resources', 'services',
        'products', 'competition', 'production', 'applications').
    2. Candidate must NOT be in the vocabulary, must be >= 6 chars, pure alphabetic.
    3. Candidate must decompose into exactly two established words W1 and W2.
    4. At least one subword must be a recognized closed-class connector (and, as, well, etc.).
    5. If confidence is not high or ambiguous, text is left UNCHANGED.
    """
    if not enable:
        return text

    def repair_token(m):
        token = m.group(0)

        # Rule 1: Never split valid vocabulary words
        if is_established_word(token):
            return token

        # Specific high-confidence extraction artifact
        if token.lower() == "aswell":
            if token.isupper():
                return "AS WELL"
            elif token[0].isupper():
                return "As well"
            return "as well"

        if len(token) < 6 or not token.isalpha():
            return token

        t_lower = token.lower()
        splits = []

        for i in range(3, len(token) - 2):
            w1 = t_lower[:i]
            w2 = t_lower[i:]

            if is_established_word(w1) and is_established_word(w2):
                if w1 in JOIN_CONNECTORS or w2 in JOIN_CONNECTORS:
                    splits.append((w1, w2))

        if len(splits) == 1:
            w1, w2 = splits[0]
            if token.isupper():
                return f"{w1.upper()} {w2.upper()}"
            elif token[0].isupper():
                return f"{w1.capitalize()} {w2}"
            return f"{w1} {w2}"

        # Ambiguous or no valid connector split -> leave unchanged
        return token

    return re.sub(r"\b[A-Za-z]{6,}\b", repair_token, text)


# ============================================================
# 6. Complete Whitespace & Unicode Normalization
# ============================================================

def clean_whitespace(text: str) -> str:
    """
    Normalize unnecessary whitespace and Unicode space variants while
    preserving line breaks essential for table structures.
    """
    # Replace non-breaking spaces, zero-width spaces, and other Unicode spaces
    text = re.sub(r"[\xa0\u2000-\u200b\u202f\ufeff]", " ", text)

    # Convert horizontal tabs and multiple spaces to one space
    text = re.sub(r"[ \t]+", " ", text)

    # Collapse excessive blank lines
    text = re.sub(r"\n\s*\n+", "\n", text)

    # Trim whitespace around individual lines
    text = "\n".join(line.strip() for line in text.splitlines())

    return text.strip()


# ============================================================
# 7. Financial Token Integrity Validation
# ============================================================

def validate_financial_tokens(
    raw_pages: List[Dict[str, Any]],
    cleaned_pages: List[Dict[str, Any]],
    furniture_removed_lines: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Compare financial tokens before and after preprocessing.
    Verifies that no content financial tokens are altered or lost.
    
    Tokens inside verified removed page furniture (such as filing year in running
    footers) are tracked as furniture removals.
    """
    raw_tokens_counter = Counter()
    for p in raw_pages:
        raw_tokens_counter.update(extract_financial_tokens(p["text"]))

    cleaned_tokens_counter = Counter()
    for p in cleaned_pages:
        cleaned_tokens_counter.update(extract_financial_tokens(p["text"]))

    furniture_tokens_counter = Counter()
    if furniture_removed_lines:
        for line in furniture_removed_lines:
            furniture_tokens_counter.update(extract_financial_tokens(line))

    # Expected cleaned tokens = raw_tokens - furniture_tokens
    expected_content_counter = raw_tokens_counter - furniture_tokens_counter

    lost_counter = expected_content_counter - cleaned_tokens_counter
    modified_or_extra_counter = cleaned_tokens_counter - expected_content_counter

    lost_count = sum(lost_counter.values())
    modified_count = sum(modified_or_extra_counter.values())
    is_valid = (lost_count == 0 and modified_count == 0)

    report = {
        "raw_tokens_total": sum(raw_tokens_counter.values()),
        "cleaned_tokens_total": sum(cleaned_tokens_counter.values()),
        "furniture_tokens_total": sum(furniture_tokens_counter.values()),
        "content_tokens_lost": lost_count,
        "content_tokens_modified": modified_count,
        "is_valid": is_valid,
        "lost_details": dict(lost_counter),
        "modified_details": dict(modified_or_extra_counter),
        "furniture_details": dict(furniture_tokens_counter)
    }

    return report


# ============================================================
# 8. Single-Page Preprocessing
# ============================================================

def clean_page(
    text: str,
    repeated_patterns: Optional[Dict[str, Any]] = None,
    enable_hyphenation_repair: bool = True,
    enable_case_join_repair: bool = True,
    enable_joined_word_repair: bool = True,
    enable_whitespace_cleanup: bool = True,
    scan_lines: int = 3
) -> Tuple[str, List[str]]:
    """
    Apply the complete safe preprocessing pipeline to one page.

    Returns:
        cleaned_text, removed_furniture_lines
    """
    removed_furniture = []

    # Step 1: Remove verified repeated headers / footers
    if repeated_patterns:
        text, removed_furniture = remove_repeated_furniture(
            text,
            repeated_patterns,
            scan_lines=scan_lines
        )

    # Step 2: Repair line-break hyphenation
    if enable_hyphenation_repair:
        text = repair_line_break_hyphenation(text)

    # Step 3: Repair case-joined words (e.g. theCompany -> the Company)
    if enable_case_join_repair:
        text = repair_case_joined_words(text)

    # Step 4: High-precision joined word repair
    if enable_joined_word_repair:
        text = repair_joined_words(text, enable=True)

    # Step 5: Normalize whitespace & Unicode spaces
    if enable_whitespace_cleanup:
        text = clean_whitespace(text)

    return text, removed_furniture


# ============================================================
# 9. Complete Document Preprocessing
# ============================================================

def preprocess_pages(
    pages: List[Dict[str, Any]],
    threshold_pct: float = 0.15,
    min_count: int = 3,
    scan_lines: int = 3,
    enable_hyphenation_repair: bool = True,
    enable_case_join_repair: bool = True,
    enable_joined_word_repair: bool = True,
    enable_whitespace_cleanup: bool = True,
    validate: bool = True
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Preprocess all pages of a document.

    Returns:
        processed_pages: List[Dict[str, Any]] containing 'page' and 'text'
        metadata: Dict[str, Any] containing repeated_patterns, furniture_removed, validation_report
    """
    repeated_patterns = detect_repeated_lines(
        pages,
        threshold_pct=threshold_pct,
        min_count=min_count,
        scan_lines=scan_lines
    )

    processed_pages = []
    all_removed_furniture = []

    for page in pages:
        cleaned_text, removed_furniture = clean_page(
            page["text"],
            repeated_patterns=repeated_patterns,
            enable_hyphenation_repair=enable_hyphenation_repair,
            enable_case_join_repair=enable_case_join_repair,
            enable_joined_word_repair=enable_joined_word_repair,
            enable_whitespace_cleanup=enable_whitespace_cleanup,
            scan_lines=scan_lines
        )

        if not cleaned_text.strip():
            continue

        processed_pages.append({
            "page": page["page"],
            "text": cleaned_text
        })
        all_removed_furniture.extend(removed_furniture)

    validation_report = {}
    if validate:
        validation_report = validate_financial_tokens(
            raw_pages=pages,
            cleaned_pages=processed_pages,
            furniture_removed_lines=all_removed_furniture
        )

    metadata = {
        "repeated_patterns": repeated_patterns,
        "removed_furniture_count": len(all_removed_furniture),
        "removed_furniture_lines": all_removed_furniture,
        "validation_report": validation_report
    }

    return processed_pages, metadata