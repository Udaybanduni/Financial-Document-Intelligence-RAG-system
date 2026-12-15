"""
Deterministic Financial Calculations Module for Financial RAG (Stage 5)
========================================================================
Executes precise Python arithmetic for growth rates, percentage changes,
margins, and differences, ensuring the LLM never performs unverified mental math.

Exposes exact operands, formulas, and formatted calculation steps.
"""

import re
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, List, Tuple


@dataclass
class CalculationResult:
    """Encapsulates a verified deterministic arithmetic calculation."""
    calculation_type: str
    operands: Dict[str, float]
    formula: str
    result_value: float
    unit: str
    formatted_explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FinancialCalculator:
    """
    Performs verified mathematical computations for financial metrics.
    """

    @staticmethod
    def percentage_change(
        old_val: float,
        new_val: float,
        label_old: str = "Base Year",
        label_new: str = "Target Year"
    ) -> CalculationResult:
        """
        Calculates percentage change: ((new_val - old_val) / abs(old_val)) * 100.
        """
        if abs(old_val) < 1e-9:
            raise ZeroDivisionError("Cannot compute percentage change with base value of zero.")

        diff = new_val - old_val
        pct = (diff / abs(old_val)) * 100.0
        pct_rounded = round(pct, 2)

        formula = f"(({label_new} - {label_old}) / abs({label_old})) * 100"
        direction = "increase" if pct >= 0 else "decrease"
        explanation = (
            f"Calculated {direction} of {abs(pct_rounded):.2f}%: "
            f"(({new_val:,.2f} - {old_val:,.2f}) / {abs(old_val):,.2f}) * 100 = {pct_rounded:+.2f}%"
        )

        return CalculationResult(
            calculation_type="percentage_change",
            operands={label_old: old_val, label_new: new_val},
            formula=formula,
            result_value=pct_rounded,
            unit="%",
            formatted_explanation=explanation
        )

    @staticmethod
    def absolute_difference(
        val1: float,
        val2: float,
        label1: str = "Value 1",
        label2: str = "Value 2",
        unit: str = "$"
    ) -> CalculationResult:
        """
        Calculates absolute difference: val2 - val1.
        """
        diff = round(val2 - val1, 2)
        formula = f"{label2} - {label1}"
        explanation = f"Difference ({label2} vs {label1}): {val2:,.2f} - {val1:,.2f} = {diff:+,.2f} ({unit})"

        return CalculationResult(
            calculation_type="absolute_difference",
            operands={label1: val1, label2: val2},
            formula=formula,
            result_value=diff,
            unit=unit,
            formatted_explanation=explanation
        )

    @staticmethod
    def extract_numbers_with_context(text: str) -> List[Tuple[float, str]]:
        """
        Extracts numbers with their currency or unit labels from raw text snippets.
        Matches formats like '$383,285', '24.5%', '14.13', '(29,915)'.
        """
        # Matches $383,285 or (29,915) or 15.5% or standalone decimals
        pattern = r"(\(?\$\s*[0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]+)?\)?|\(?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?\)?|[0-9]+\.[0-9]+%?)"
        matches = []
        for m in re.finditer(pattern, text):
            raw = m.group(1).strip()
            # Clean number
            clean = raw.replace("$", "").replace(",", "").replace("%", "").strip()
            is_neg = False
            if clean.startswith("(") and clean.endswith(")"):
                is_neg = True
                clean = clean[1:-1]
            try:
                val = float(clean)
                if is_neg:
                    val = -val
                matches.append((val, raw))
            except ValueError:
                continue
        return matches
