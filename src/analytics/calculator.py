"""
Deterministic Financial Analytics Calculator (Stage 6)
======================================================
Executes verified Python arithmetic for:
  - Year-over-Year (YoY) percentage growth
  - Absolute financial change
  - Operating, Gross, and Net Margins
  - Compound Annual Growth Rate (CAGR)
  - Multi-year series metrics

Guarantees:
  - Zero LLM arithmetic: All calculations executed deterministically.
  - Negative-base YoY handling with explicit loss/profit transition explanations.
  - Non-positive CAGR guard (refuses <= 0 values without producing complex/NaN numbers).
  - Near-zero revenue guard on margin calculations.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional, List, Tuple

from analytics.normalizer import FinancialNumberNormalizer, NormalizedNumber


@dataclass
class CalculationRecord:
    """Detailed record of a deterministic calculation step."""
    calculation_type: str
    formula: str
    result_value: float
    result_unit: str
    operands: Dict[str, float]
    formatted_explanation: str
    context_notes: List[str] = field(default_factory=list)
    provenance: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DeterministicAnalyticsCalculator:
    """
    Mathematical engine for financial statements and valuation metrics.
    Guarantees:
      - Zero LLM arithmetic: All calculations executed deterministically in Python.
      - Negative-base YoY handling with explicit loss/profit transition explanations.
      - Non-positive CAGR guard (refuses <= 0 values without producing complex/NaN numbers).
      - Near-zero revenue guard on margin calculations.
      - Explicit unit compatibility and unresolved unit refusal.
    """

    @staticmethod
    def calculate_yoy_growth(
        val_prior: float,
        val_current: float,
        year_prior: int,
        year_current: int,
        unit_label: str = "$ millions"
    ) -> CalculationRecord:
        """
        Calculates YoY percentage growth: ((val_current - val_prior) / abs(val_prior)) * 100.
        Handles negative-base transitions safely:
          - positive -> positive
          - negative -> negative
          - negative -> positive (turnaround)
          - positive -> negative (downturn)
          - zero base -> raises ZeroDivisionError
        """
        if abs(val_prior) < 1e-9:
            raise ZeroDivisionError(
                f"Cannot compute YoY growth from {year_prior} to {year_current}: base value in {year_prior} is zero."
            )

        diff = val_current - val_prior
        pct = (diff / abs(val_prior)) * 100.0
        pct_rounded = round(pct, 2)

        formula = f"(({year_current} - {year_prior}) / abs({year_prior})) * 100"
        notes = []

        # Analyze sign transition
        if val_prior > 0 and val_current > 0:
            direction = "increase" if pct >= 0 else "decrease"
            explanation = (
                f"YoY {direction} of {abs(pct_rounded):.2f}%: "
                f"(({val_current:,.2f} - {val_prior:,.2f}) / {val_prior:,.2f}) * 100 = {pct_rounded:+.2f}%"
            )
        elif val_prior < 0 and val_current > 0:
            notes.append(f"Turnaround from net loss ({val_prior:,.2f} {unit_label}) to net profit ({val_current:,.2f} {unit_label}).")
            explanation = (
                f"Positive turnaround of {pct_rounded:+.2f}%: "
                f"(({val_current:,.2f} - ({val_prior:,.2f})) / abs({val_prior:,.2f})) * 100 = {pct_rounded:+.2f}%"
            )
        elif val_prior > 0 and val_current < 0:
            notes.append(f"Downturn from net profit ({val_prior:,.2f} {unit_label}) to net loss ({val_current:,.2f} {unit_label}).")
            explanation = (
                f"Downturn to loss of {pct_rounded:+.2f}%: "
                f"(({val_current:,.2f} - {val_prior:,.2f}) / {val_prior:,.2f}) * 100 = {pct_rounded:+.2f}%"
            )
        else:
            # Both negative: val_prior < 0 and val_current < 0
            if val_current > val_prior:
                notes.append("Reduction in net loss.")
                direction = "loss reduction (improvement)"
            else:
                notes.append("Expansion in net loss.")
                direction = "loss expansion (deterioration)"
            explanation = (
                f"Net {direction} of {pct_rounded:+.2f}%: "
                f"(({val_current:,.2f} - ({val_prior:,.2f})) / abs({val_prior:,.2f})) * 100 = {pct_rounded:+.2f}%"
            )

        return CalculationRecord(
            calculation_type="yoy_growth",
            formula=formula,
            result_value=pct_rounded,
            result_unit="%",
            operands={f"FY_{year_prior}": val_prior, f"FY_{year_current}": val_current},
            formatted_explanation=explanation,
            context_notes=notes
        )

    @classmethod
    def calculate_yoy_growth_from_normalized(
        cls,
        norm_prior: NormalizedNumber,
        norm_current: NormalizedNumber,
        year_prior: int,
        year_current: int,
        provenance: Optional[Dict[str, Any]] = None
    ) -> CalculationRecord:
        """Calculates YoY growth directly from NormalizedNumber instances with unit validation."""
        v1, v2, unit_label = FinancialNumberNormalizer.align_to_common_unit(norm_prior, norm_current)
        rec = cls.calculate_yoy_growth(v1, v2, year_prior, year_current, unit_label=unit_label)
        rec.provenance = provenance
        return rec

    @staticmethod
    def calculate_absolute_change(
        val_prior: float,
        val_current: float,
        year_prior: int,
        year_current: int,
        unit_label: str = "$ millions"
    ) -> CalculationRecord:
        """
        Calculates absolute dollar change: val_current - val_prior.
        """
        diff = round(val_current - val_prior, 2)
        formula = f"FY_{year_current} - FY_{year_prior}"
        explanation = (
            f"Absolute change ({year_prior} to {year_current}): "
            f"{val_current:,.2f} - {val_prior:,.2f} = {diff:+,.2f} ({unit_label})"
        )

        return CalculationRecord(
            calculation_type="absolute_change",
            formula=formula,
            result_value=diff,
            result_unit=unit_label,
            operands={f"FY_{year_prior}": val_prior, f"FY_{year_current}": val_current},
            formatted_explanation=explanation
        )

    @classmethod
    def calculate_absolute_change_from_normalized(
        cls,
        norm_prior: NormalizedNumber,
        norm_current: NormalizedNumber,
        year_prior: int,
        year_current: int,
        provenance: Optional[Dict[str, Any]] = None
    ) -> CalculationRecord:
        """Calculates absolute change directly from NormalizedNumber instances with unit validation."""
        v1, v2, unit_label = FinancialNumberNormalizer.align_to_common_unit(norm_prior, norm_current)
        rec = cls.calculate_absolute_change(v1, v2, year_prior, year_current, unit_label=unit_label)
        rec.provenance = provenance
        return rec

    @staticmethod
    def calculate_margin(
        numerator_val: float,
        revenue_val: float,
        margin_name: str = "operating_margin",
        year: Optional[int] = None
    ) -> CalculationRecord:
        """
        Calculates margin percentage: (numerator_val / revenue_val) * 100.
        Refuses zero or near-zero revenue.
        """
        if abs(revenue_val) < 1e-9:
            raise ZeroDivisionError(
                f"Cannot calculate {margin_name}: revenue is zero or near-zero ({revenue_val})."
            )

        margin_pct = round((numerator_val / revenue_val) * 100.0, 2)
        yr_label = f" for FY{year}" if year else ""
        formula = f"({numerator_val:,.2f} / {revenue_val:,.2f}) * 100"
        explanation = (
            f"Calculated {margin_name}{yr_label}: "
            f"({numerator_val:,.2f} / {revenue_val:,.2f}) * 100 = {margin_pct:.2f}%"
        )

        return CalculationRecord(
            calculation_type="margin",
            formula=formula,
            result_value=margin_pct,
            result_unit="%",
            operands={"numerator": numerator_val, "revenue": revenue_val},
            formatted_explanation=explanation
        )

    @classmethod
    def calculate_gross_margin(
        cls,
        gross_profit: float,
        revenue: float,
        year: Optional[int] = None
    ) -> CalculationRecord:
        """Calculates Gross Margin: (Gross Profit / Revenue) * 100."""
        return cls.calculate_margin(
            numerator_val=gross_profit,
            revenue_val=revenue,
            margin_name="Gross Margin",
            year=year
        )

    @classmethod
    def calculate_operating_margin(
        cls,
        operating_income: float,
        revenue: float,
        year: Optional[int] = None
    ) -> CalculationRecord:
        """Calculates Operating Margin: (Operating Income / Revenue) * 100."""
        return cls.calculate_margin(
            numerator_val=operating_income,
            revenue_val=revenue,
            margin_name="Operating Margin",
            year=year
        )

    @classmethod
    def calculate_net_margin(
        cls,
        net_income: float,
        revenue: float,
        year: Optional[int] = None
    ) -> CalculationRecord:
        """Calculates Net Profit Margin: (Net Income / Revenue) * 100."""
        return cls.calculate_margin(
            numerator_val=net_income,
            revenue_val=revenue,
            margin_name="Net Profit Margin",
            year=year
        )

    @classmethod
    def calculate_margin_from_normalized(
        cls,
        norm_numerator: NormalizedNumber,
        norm_revenue: NormalizedNumber,
        margin_name: str = "Operating Margin",
        year: Optional[int] = None,
        provenance: Optional[Dict[str, Any]] = None
    ) -> CalculationRecord:
        """Calculates margin from NormalizedNumber instances with unit validation."""
        v1, v2, _ = FinancialNumberNormalizer.align_to_common_unit(norm_numerator, norm_revenue)
        rec = cls.calculate_margin(v1, v2, margin_name=margin_name, year=year)
        rec.provenance = provenance
        return rec

    @staticmethod
    def calculate_cagr(
        val_start: float,
        val_end: float,
        year_start: int,
        year_end: int
    ) -> CalculationRecord:
        """
        Calculates Compound Annual Growth Rate: ((val_end / val_start) ** (1 / n) - 1) * 100.
        Refuses non-positive initial or terminal values (<= 0).
        """
        n = year_end - year_start
        if n <= 0:
            raise ValueError(f"CAGR requires year_end ({year_end}) > year_start ({year_start}).")

        if val_start <= 0 or val_end <= 0:
            raise ValueError(
                f"CAGR is mathematically undefined when initial value ({val_start}) or ending value ({val_end}) is non-positive (<= 0)."
            )

        ratio = val_end / val_start
        cagr_pct = round(((ratio ** (1.0 / n)) - 1.0) * 100.0, 2)

        formula = f"((val_{year_end} / val_{year_start}) ** (1 / {n}) - 1) * 100"
        explanation = (
            f"Calculated {n}-year CAGR ({year_start} to {year_end}): "
            f"(({val_end:,.2f} / {val_start:,.2f}) ** (1/{n}) - 1) * 100 = {cagr_pct:+.2f}%"
        )

        return CalculationRecord(
            calculation_type="cagr",
            formula=formula,
            result_value=cagr_pct,
            result_unit="%",
            operands={f"FY_{year_start}": val_start, f"FY_{year_end}": val_end},
            formatted_explanation=explanation
        )

    @classmethod
    def calculate_cagr_from_normalized(
        cls,
        norm_start: NormalizedNumber,
        norm_end: NormalizedNumber,
        year_start: int,
        year_end: int,
        provenance: Optional[Dict[str, Any]] = None
    ) -> CalculationRecord:
        """Calculates CAGR from NormalizedNumber instances with unit validation."""
        v1, v2, _ = FinancialNumberNormalizer.align_to_common_unit(norm_start, norm_end)
        rec = cls.calculate_cagr(v1, v2, year_start, year_end)
        rec.provenance = provenance
        return rec
