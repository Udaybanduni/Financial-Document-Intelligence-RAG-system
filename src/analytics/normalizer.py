"""
Financial Number Normalizer (Stage 6)
=====================================
Robust parser and normalizer for SEC Form 10-K financial numbers.
Safely extracts and standardizes:
  - Currencies with commas and decimals: $352,583.50
  - Magnitude units: million, billion, thousand
  - Accounting parentheses as negatives: (765), $(1,234.56)
  - Percentages: 15.5%, -2.1%
  - Per-share amounts (EPS): $3.29 per share, $11.80
  - Unresolved unit state: NEVER silently guesses units when absent.
"""

import re
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any, Tuple


@dataclass
class NormalizedNumber:
    """Standardized representation of an extracted financial number with explicit unit tracking."""
    raw_token: str
    raw_value: float
    is_negative: bool
    unit: str  # "million", "billion", "thousand", "usd", "percentage", "usd_per_share", "unresolved"
    is_unit_resolved: bool
    currency: Optional[str] = None  # "USD" or None
    normalized_usd: Optional[float] = None  # Full dollar amount if currency and unit are resolved
    context_note: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FinancialNumberNormalizer:
    """
    Parses and normalizes financial numbers from raw disclosures.
    """

    # Detect global table unit indicators in SEC text
    TABLE_UNIT_PATTERNS = [
        (r"\bin\s*billions\b|\(in\s*billions\b", "billion"),
        (r"\bin\s*millions\b|\(in\s*millions\b", "million"),
        (r"\bin\s*thousands\b|\(in\s*thousands\b", "thousand")
    ]

    # Token-level regex matching financial values
    TOKEN_REGEX = re.compile(
        # Group 1: Accounting negative with optional currency, e.g. ($(1,234.56)), (765), ($29,915)
        r"(\(\s*\$?\s*\d+(?:,\d{3})*(?:\.\d+)?\s*(?:million|billion|thousand|[mMbBkK])?\s*\))"
        # Group 2: Currency format, e.g. $352,583 million, $1.2B, $11.80
        r"|(\$\s*[-+]?\d+(?:,\d{3})*(?:\.\d+)?\s*(?:million|billion|thousand|[mMbBkK]|per\s+share)?)"
        # Group 3: Percentage, e.g. 15.5%, -2.1%, +4.8%
        r"|([-+]?\d+(?:\.\d+)?\s*%)"
        # Group 4: Number followed explicitly by unit or per share, e.g. 352,583 million, 11.80 per share
        r"|(\b\d+(?:,\d{3})*(?:\.\d+)?\s*(?:million|billion|thousand|per\s+share)\b)"
        # Group 5: Standalone number with commas, e.g. 383,285
        r"|(\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b)",
        re.IGNORECASE
    )

    @classmethod
    def detect_table_unit(cls, text: str) -> Optional[str]:
        """Detects whether a snippet or table header specifies a global reporting unit."""
        lower = text.lower()
        for pat, unit in cls.TABLE_UNIT_PATTERNS:
            if re.search(pat, lower):
                return unit
        return None

    @classmethod
    def normalize_token(
        cls,
        token: str,
        context: Optional[str] = None,
        default_unit: Optional[str] = None
    ) -> NormalizedNumber:
        """
        Normalizes an individual financial number token.
        Enforces rule: Never silently assumes a unit. If unresolved, unit='unresolved'.
        """
        raw_str = token.strip()
        clean = raw_str.replace(",", "").strip()

        # 1. Determine Sign and Currency
        has_currency = "$" in raw_str or (context and "$" in context)
        currency = "USD" if has_currency else None

        is_neg = False
        if ("(" in raw_str and ")" in raw_str) or clean.startswith("-"):
            is_neg = True

        # 2. Determine Unit & Suffix
        unit = "unresolved"
        is_unit_resolved = False

        lower_token = raw_str.lower()
        if "%" in lower_token:
            unit = "percentage"
            is_unit_resolved = True
            clean = clean.replace("%", "").strip()
        elif "per share" in lower_token or (context and "per share" in context.lower() and ("eps" in context.lower() or "diluted" in context.lower())):
            unit = "usd_per_share"
            is_unit_resolved = True
            clean = re.sub(r"per\s+share", "", clean, flags=re.IGNORECASE).strip()
        elif "billion" in lower_token or lower_token.endswith("b"):
            unit = "billion"
            is_unit_resolved = True
            clean = re.sub(r"billion|[bB]", "", clean).strip()
        elif "million" in lower_token or lower_token.endswith("m"):
            unit = "million"
            is_unit_resolved = True
            clean = re.sub(r"million|[mM]", "", clean).strip()
        elif "thousand" in lower_token or lower_token.endswith("k"):
            unit = "thousand"
            is_unit_resolved = True
            clean = re.sub(r"thousand|[kK]", "", clean).strip()
        else:
            # Check context for table unit or pass default
            ctx_unit = cls.detect_table_unit(context) if context else None
            if ctx_unit:
                unit = ctx_unit
                is_unit_resolved = True
            elif default_unit in ["million", "billion", "thousand", "usd", "percentage", "usd_per_share"]:
                unit = default_unit
                is_unit_resolved = True
            elif has_currency and not any(k in lower_token for k in ["million", "billion"]):
                # Explicit dollar amount without magnitude (e.g. $11.80 diluted EPS or small fee)
                try:
                    # Clean digits first
                    c_num = re.sub(r"[^\d.]", "", clean)
                    v_temp = float(c_num)
                    if 0 < v_temp < 100 and context and ("per share" in context.lower() or "eps" in context.lower()):
                        unit = "usd_per_share"
                        is_unit_resolved = True
                    else:
                        unit = "unresolved"
                        is_unit_resolved = False
                except ValueError:
                    unit = "unresolved"
                    is_unit_resolved = False
            else:
                unit = "unresolved"
                is_unit_resolved = False

        # Clean remaining parentheses, dollar signs, plus/minus, and whitespace
        clean = re.sub(r"[\(\)\$\+\-\s]", "", clean)

        # 3. Parse Numerical Value
        try:
            val = float(clean)
            if is_neg:
                val = -abs(val)
        except ValueError:
            val = 0.0

        # 4. Compute Normalized Base USD Amount (if currency and unit are resolved)
        normalized_usd: Optional[float] = None
        if currency == "USD" and is_unit_resolved:
            if unit == "billion":
                normalized_usd = round(val * 1e9, 2)
            elif unit == "million":
                normalized_usd = round(val * 1e6, 2)
            elif unit == "thousand":
                normalized_usd = round(val * 1e3, 2)
            elif unit == "usd":
                normalized_usd = round(val, 2)

        return NormalizedNumber(
            raw_token=raw_str,
            raw_value=val,
            is_negative=is_neg,
            unit=unit,
            is_unit_resolved=is_unit_resolved,
            currency=currency,
            normalized_usd=normalized_usd,
            context_note=f"Unit resolved: {unit}" if is_unit_resolved else "Unit unresolved: no reliable unit found"
        )

    @classmethod
    def extract_and_normalize(
        cls,
        text: str,
        default_table_unit: Optional[str] = None
    ) -> List[NormalizedNumber]:
        """
        Extracts all financial numbers from text and normalizes each.
        """
        table_unit = cls.detect_table_unit(text) or default_table_unit
        results: List[NormalizedNumber] = []

        for match in cls.TOKEN_REGEX.finditer(text):
            raw_match = match.group(0).strip()
            # Extract surrounding 60-character context window
            start_idx = max(0, match.start() - 30)
            end_idx = min(len(text), match.end() + 30)
            local_context = text[start_idx:end_idx]

            norm = cls.normalize_token(
                token=raw_match,
                context=local_context,
                default_unit=table_unit
            )
            results.append(norm)

        return results

    @staticmethod
    def align_to_common_unit(
        num1: NormalizedNumber,
        num2: NormalizedNumber,
        target_unit: str = "million"
    ) -> Tuple[float, float, str]:
        """
        Aligns two numbers to a common unit (e.g. million) for mathematical operations.
        Raises ValueError if either unit is unresolved or incompatible.
        """
        if not num1.is_unit_resolved or not num2.is_unit_resolved:
            raise ValueError(
                f"Cannot perform calculation: unresolved units detected (num1='{num1.unit}', num2='{num2.unit}')."
            )

        if num1.unit == "percentage" or num2.unit == "percentage":
            if num1.unit != num2.unit:
                raise ValueError("Cannot combine percentage with currency/absolute value.")
            return num1.raw_value, num2.raw_value, "%"

        if num1.unit == "usd_per_share" or num2.unit == "usd_per_share":
            if num1.unit != num2.unit:
                raise ValueError("Cannot combine per-share amount with total currency.")
            return num1.raw_value, num2.raw_value, "$ per share"

        # Currency magnitude conversion
        def to_target(num: NormalizedNumber) -> float:
            if num.normalized_usd is not None:
                if target_unit == "billion":
                    return num.normalized_usd / 1e9
                elif target_unit == "million":
                    return num.normalized_usd / 1e6
                elif target_unit == "thousand":
                    return num.normalized_usd / 1e3
                elif target_unit == "usd":
                    return num.normalized_usd
            # If same unit
            if num.unit == target_unit:
                return num.raw_value
            raise ValueError(f"Unsupported magnitude alignment for unit '{num.unit}' to '{target_unit}'.")

        v1 = to_target(num1)
        v2 = to_target(num2)
        return round(v1, 4), round(v2, 4), f"$ {target_unit}"
