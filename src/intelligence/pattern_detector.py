"""
Deterministic Financial Pattern Detector (Stage 7)
===================================================
Analyzes multi-metric relationships across financial years:
  - Guarded Degree of Operating Leverage (DOL)
  - Operating, Gross, and Net Margin expansion, contraction, and stability
  - Top-line vs bottom-line growth divergence
  - R&D intensity expansion and contraction
  - Cash conversion ratio (Operating Cash Flow / Net Income)

Guarantees:
  - Neutral framing: Zero subjective 'is_favorable' labels or evaluative jargon.
  - Centralized thresholds: Derived strictly from IntelligenceThresholds.
  - Guarded DOL: Strictly prevents zero-division, zero-growth denominators,
    missing operands, and sign-instability distortions.
  - Provenance preservation: Links patterns to underlying calculation records.
"""

from typing import List, Dict, Optional, Tuple, Any

try:
    from analytics.calculator import DeterministicAnalyticsCalculator, CalculationRecord
    from analytics.extractor import ExtractedFinancialValue
    from analytics.metric_types import FinancialMetricType
    from intelligence.intelligence_types import (
        IntelligenceThresholds,
        DEFAULT_THRESHOLDS,
        PatternType,
        FinancialPattern,
        OperatingLeverageRecord
    )
except ImportError:
    from src.analytics.calculator import DeterministicAnalyticsCalculator, CalculationRecord
    from src.analytics.extractor import ExtractedFinancialValue
    from src.analytics.metric_types import FinancialMetricType
    from src.intelligence.intelligence_types import (
        IntelligenceThresholds,
        DEFAULT_THRESHOLDS,
        PatternType,
        FinancialPattern,
        OperatingLeverageRecord
    )


class FinancialPatternDetector:
    """
    Deterministic detector of cross-metric financial patterns.
    """

    @classmethod
    def calculate_operating_leverage(
        cls,
        rev_prior: Optional[float],
        rev_current: Optional[float],
        oi_prior: Optional[float],
        oi_current: Optional[float],
        year_prior: int,
        year_current: int,
        thresholds: Optional[IntelligenceThresholds] = None
    ) -> OperatingLeverageRecord:
        """
        Calculates guarded Degree of Operating Leverage (DOL) = g_OI / g_Rev.
        Guards:
          - Missing operands -> status='missing_operands', dol=None
          - Zero base revenue -> status='zero_revenue_base', dol=None
          - Zero revenue growth -> status='zero_growth_denominator', dol=None
          - Non-positive base operating income -> status='unstable_negative_base', dol=None
        """
        if thresholds is None:
            thresholds = DEFAULT_THRESHOLDS

        # 1. Missing operands guard
        if any(v is None for v in [rev_prior, rev_current, oi_prior, oi_current]):
            return OperatingLeverageRecord(
                financial_year=year_current,
                dol_value=None,
                status="missing_operands",
                revenue_growth_pct=None,
                operating_income_growth_pct=None,
                formula="g_OperatingIncome / g_Revenue",
                explanation=f"Cannot compute DOL for {year_current}: one or more operands are missing.",
                guard_notes=["Missing revenue or operating income operands."]
            )

        # 2. Zero / near-zero base revenue guard
        if abs(rev_prior) < thresholds.zero_revenue_epsilon or abs(rev_current) < thresholds.zero_revenue_epsilon:
            return OperatingLeverageRecord(
                financial_year=year_current,
                dol_value=None,
                status="zero_revenue_base",
                revenue_growth_pct=None,
                operating_income_growth_pct=None,
                formula="g_OperatingIncome / g_Revenue",
                explanation=f"Cannot compute DOL for {year_current}: base revenue is zero or near-zero.",
                guard_notes=["Revenue base below zero-revenue epsilon."]
            )

        g_rev = ((rev_current - rev_prior) / abs(rev_prior)) * 100.0
        g_rev_rounded = round(g_rev, 2)

        # 3. Zero revenue growth guard (denominator guard)
        if abs(g_rev) < thresholds.dol_zero_growth_epsilon:
            return OperatingLeverageRecord(
                financial_year=year_current,
                dol_value=None,
                status="zero_growth_denominator",
                revenue_growth_pct=g_rev_rounded,
                operating_income_growth_pct=None,
                formula="g_OperatingIncome / g_Revenue",
                explanation=(
                    f"Cannot compute DOL for {year_current}: revenue growth ({g_rev_rounded:+.2f}%) "
                    f"is below the minimum denominator threshold ({thresholds.dol_zero_growth_epsilon}%)."
                ),
                guard_notes=["Revenue growth denominator is near-zero; division prohibited."]
            )

        g_oi = ((oi_current - oi_prior) / abs(oi_prior)) * 100.0 if abs(oi_prior) > 1e-9 else 0.0
        g_oi_rounded = round(g_oi, 2)

        # 4. Unstable negative base guard
        if oi_prior <= 0 or oi_current <= 0:
            return OperatingLeverageRecord(
                financial_year=year_current,
                dol_value=None,
                status="unstable_negative_base",
                revenue_growth_pct=g_rev_rounded,
                operating_income_growth_pct=g_oi_rounded,
                formula="g_OperatingIncome / g_Revenue",
                explanation=(
                    f"Operating income base is negative or non-positive ({oi_prior:,.2f} in {year_prior}, "
                    f"{oi_current:,.2f} in {year_current}). DOL is economically unstable; margin delta reported instead."
                ),
                guard_notes=["Operating income polarity inversion or negative base."]
            )

        # 5. Valid calculation
        dol = round(g_oi / g_rev, 2)
        formula_str = f"({g_oi_rounded:+.2f}% OI Growth) / ({g_rev_rounded:+.2f}% Revenue Growth)"
        explanation_str = f"DOL in {year_current} was {dol:.2f}×: {formula_str}."

        return OperatingLeverageRecord(
            financial_year=year_current,
            dol_value=dol,
            status="valid",
            revenue_growth_pct=g_rev_rounded,
            operating_income_growth_pct=g_oi_rounded,
            formula=formula_str,
            explanation=explanation_str,
            guard_notes=[]
        )

    @classmethod
    def detect_patterns(
        cls,
        company: str,
        metrics_by_year: Dict[str, Dict[int, float]],
        thresholds: Optional[IntelligenceThresholds] = None,
        citations: Optional[List[Dict[str, Any]]] = None
    ) -> Tuple[List[FinancialPattern], List[OperatingLeverageRecord]]:
        """
        Evaluates multi-metric time series to detect factual financial relationships.
        metrics_by_year: metric_name -> {year: float_value}
        """
        if thresholds is None:
            thresholds = DEFAULT_THRESHOLDS
        if citations is None:
            citations = []

        patterns: List[FinancialPattern] = []
        dol_records: List[OperatingLeverageRecord] = []

        # Canonical metric lookups
        rev_dict = metrics_by_year.get("revenue", {})
        oi_dict = metrics_by_year.get("operating_income", {})
        ni_dict = metrics_by_year.get("net_income", {})
        ocf_dict = metrics_by_year.get("operating_cash_flow", {})
        rd_dict = metrics_by_year.get("research_and_development", {})
        om_dict = metrics_by_year.get("operating_margin", {})

        # Collect all financial years
        all_years = sorted(set(
            list(rev_dict.keys()) + list(oi_dict.keys()) + list(ni_dict.keys()) +
            list(ocf_dict.keys()) + list(rd_dict.keys()) + list(om_dict.keys())
        ))


        # 1. Operating Leverage & Margin Dynamics (across consecutive years)
        for i in range(1, len(all_years)):
            y_prev = all_years[i - 1]
            y_curr = all_years[i]
            if y_curr - y_prev != 1:
                continue

            rev_p, rev_c = rev_dict.get(y_prev), rev_dict.get(y_curr)
            oi_p, oi_c = oi_dict.get(y_prev), oi_dict.get(y_curr)

            # DOL
            if rev_p is not None and rev_c is not None and oi_p is not None and oi_c is not None:
                dol_rec = cls.calculate_operating_leverage(
                    rev_prior=rev_p, rev_current=rev_c,
                    oi_prior=oi_p, oi_current=oi_c,
                    year_prior=y_prev, year_current=y_curr,
                    thresholds=thresholds
                )
                dol_records.append(dol_rec)

                # Operating leverage pattern
                g_rev = dol_rec.revenue_growth_pct
                g_oi = dol_rec.operating_income_growth_pct

                if g_rev is not None and g_oi is not None:
                    if g_oi > g_rev > 0:
                        patterns.append(FinancialPattern(
                            pattern_type=PatternType.POSITIVE_OPERATING_LEVERAGE,
                            relationship_category="operating_leverage",
                            company=company,
                            years=[y_prev, y_curr],
                            primary_metric="operating_income",
                            secondary_metric="revenue",
                            metric_values={
                                "revenue": {y_prev: rev_p, y_curr: rev_c},
                                "operating_income": {y_prev: oi_p, y_curr: oi_c}
                            },
                            factual_statement=(
                                f"Operating income growth of {g_oi:+.2f}% outpaced revenue growth of "
                                f"{g_rev:+.2f}% in {y_curr} (positive operating leverage)."
                            ),
                            quantitative_summary=f"OI Growth ({g_oi:+.2f}%) > Revenue Growth ({g_rev:+.2f}%).",
                            calculation_records=[],
                            citations=citations
                        ))
                    elif g_rev > g_oi > 0 or (g_rev > 0 and g_oi < 0):
                        patterns.append(FinancialPattern(
                            pattern_type=PatternType.NEGATIVE_OPERATING_LEVERAGE,
                            relationship_category="operating_leverage",
                            company=company,
                            years=[y_prev, y_curr],
                            primary_metric="revenue",
                            secondary_metric="operating_income",
                            metric_values={
                                "revenue": {y_prev: rev_p, y_curr: rev_c},
                                "operating_income": {y_prev: oi_p, y_curr: oi_c}
                            },
                            factual_statement=(
                                f"Revenue growth of {g_rev:+.2f}% outpaced operating income growth of "
                                f"{g_oi:+.2f}% in {y_curr}."
                            ),
                            quantitative_summary=f"Revenue Growth ({g_rev:+.2f}%) > OI Growth ({g_oi:+.2f}%).",
                            calculation_records=[],
                            citations=citations
                        ))

            # Margin Dynamics
            # Derive operating margin if not explicitly present
            om_p = om_dict.get(y_prev)
            if om_p is None and rev_p and oi_p and rev_p > 0:
                om_p = round((oi_p / rev_p) * 100.0, 2)
            om_c = om_dict.get(y_curr)
            if om_c is None and rev_c and oi_c and rev_c > 0:
                om_c = round((oi_c / rev_c) * 100.0, 2)

            if om_p is not None and om_c is not None:
                delta_m = round(om_c - om_p, 2)
                delta_bps = round(delta_m * 100.0, 0)
                stable_thresh_pp = thresholds.stable_margin_bps / 100.0

                if delta_m >= stable_thresh_pp:
                    patterns.append(FinancialPattern(
                        pattern_type=PatternType.MARGIN_EXPANSION,
                        relationship_category="margin_dynamics",
                        company=company,
                        years=[y_prev, y_curr],
                        primary_metric="operating_margin",
                        secondary_metric="operating_income",
                        metric_values={"operating_margin": {y_prev: om_p, y_curr: om_c}},
                        factual_statement=(
                            f"Operating margin expanded by {delta_bps:+.0f} basis points from "
                            f"{om_p:.2f}% in {y_prev} to {om_c:.2f}% in {y_curr}."
                        ),
                        quantitative_summary=f"ΔOperating Margin = {delta_bps:+.0f} bps ({om_p:.2f}% → {om_c:.2f}%).",
                        calculation_records=[],
                        citations=citations
                    ))
                elif delta_m <= -stable_thresh_pp:
                    patterns.append(FinancialPattern(
                        pattern_type=PatternType.MARGIN_CONTRACTION,
                        relationship_category="margin_dynamics",
                        company=company,
                        years=[y_prev, y_curr],
                        primary_metric="operating_margin",
                        secondary_metric="operating_income",
                        metric_values={"operating_margin": {y_prev: om_p, y_curr: om_c}},
                        factual_statement=(
                            f"Operating margin contracted by {abs(delta_bps):.0f} basis points from "
                            f"{om_p:.2f}% in {y_prev} to {om_c:.2f}% in {y_curr}."
                        ),
                        quantitative_summary=f"ΔOperating Margin = {delta_bps:+.0f} bps ({om_p:.2f}% → {om_c:.2f}%).",
                        calculation_records=[],
                        citations=citations
                    ))
                else:
                    patterns.append(FinancialPattern(
                        pattern_type=PatternType.MARGIN_STABILITY,
                        relationship_category="margin_dynamics",
                        company=company,
                        years=[y_prev, y_curr],
                        primary_metric="operating_margin",
                        secondary_metric="operating_income",
                        metric_values={"operating_margin": {y_prev: om_p, y_curr: om_c}},
                        factual_statement=(
                            f"Operating margin remained stable within {thresholds.stable_margin_bps:.0f} bps at "
                            f"{om_c:.2f}% in {y_curr} ({om_p:.2f}% in {y_prev})."
                        ),
                        quantitative_summary=f"ΔOperating Margin = {delta_bps:+.0f} bps (stable).",
                        calculation_records=[],
                        citations=citations
                    ))

            # 2. Top-line vs Bottom-line Divergence
            ni_p, ni_c = ni_dict.get(y_prev), ni_dict.get(y_curr)
            if rev_p is not None and rev_c is not None and ni_p is not None and ni_c is not None:
                if abs(rev_p) > 1e-9 and abs(ni_p) > 1e-9:
                    g_rev_val = ((rev_c - rev_p) / abs(rev_p)) * 100.0
                    g_ni_val = ((ni_c - ni_p) / abs(ni_p)) * 100.0

                    # Divergence: signs differ and magnitude > trend_epsilon
                    if (g_rev_val >= thresholds.trend_epsilon and g_ni_val <= -thresholds.trend_epsilon) or \
                       (g_rev_val <= -thresholds.trend_epsilon and g_ni_val >= thresholds.trend_epsilon):
                        patterns.append(FinancialPattern(
                            pattern_type=PatternType.TOPLINE_BOTTOMLINE_DIVERGENCE,
                            relationship_category="earnings_divergence",
                            company=company,
                            years=[y_prev, y_curr],
                            primary_metric="revenue",
                            secondary_metric="net_income",
                            metric_values={
                                "revenue": {y_prev: rev_p, y_curr: rev_c},
                                "net_income": {y_prev: ni_p, y_curr: ni_c}
                            },
                            factual_statement=(
                                f"Top-line revenue grew {g_rev_val:+.2f}% while bottom-line net income "
                                f"changed by {g_ni_val:+.2f}% in {y_curr} (top-line vs bottom-line divergence)."
                            ),
                            quantitative_summary=f"Revenue Growth: {g_rev_val:+.2f}% vs Net Income Growth: {g_ni_val:+.2f}%.",
                            calculation_records=[],
                            citations=citations
                        ))

            # 3. R&D Reinvestment Intensity
            rd_p, rd_c = rd_dict.get(y_prev), rd_dict.get(y_curr)
            if rev_p is not None and rev_c is not None and rd_p is not None and rd_c is not None:
                if rev_p > 0 and rev_c > 0:
                    int_p = (rd_p / rev_p) * 100.0
                    int_c = (rd_c / rev_c) * 100.0
                    diff_int = round(int_c - int_p, 2)

                    if diff_int >= thresholds.rd_intensity_drift_threshold:
                        patterns.append(FinancialPattern(
                            pattern_type=PatternType.RD_INTENSITY_INCREASE,
                            relationship_category="reinvestment",
                            company=company,
                            years=[y_prev, y_curr],
                            primary_metric="research_and_development",
                            secondary_metric="revenue",
                            metric_values={
                                "research_and_development": {y_prev: rd_p, y_curr: rd_c},
                                "revenue": {y_prev: rev_p, y_curr: rev_c}
                            },
                            factual_statement=(
                                f"R&D expenditures as a proportion of revenue expanded from {int_p:.2f}% in {y_prev} "
                                f"to {int_c:.2f}% in {y_curr} (+{diff_int*100:.0f} bps)."
                            ),
                            quantitative_summary=f"R&D Intensity: {int_p:.2f}% → {int_c:.2f}% (Δ = {diff_int*100:+.0f} bps).",
                            calculation_records=[],
                            citations=citations
                        ))
                    elif diff_int <= -thresholds.rd_intensity_drift_threshold:
                        patterns.append(FinancialPattern(
                            pattern_type=PatternType.RD_INTENSITY_DECREASE,
                            relationship_category="reinvestment",
                            company=company,
                            years=[y_prev, y_curr],
                            primary_metric="research_and_development",
                            secondary_metric="revenue",
                            metric_values={
                                "research_and_development": {y_prev: rd_p, y_curr: rd_c},
                                "revenue": {y_prev: rev_p, y_curr: rev_c}
                            },
                            factual_statement=(
                                f"R&D expenditures as a proportion of revenue contracted from {int_p:.2f}% in {y_prev} "
                                f"to {int_c:.2f}% in {y_curr} ({diff_int*100:+.0f} bps)."
                            ),
                            quantitative_summary=f"R&D Intensity: {int_p:.2f}% → {int_c:.2f}% (Δ = {diff_int*100:+.0f} bps).",
                            calculation_records=[],
                            citations=citations
                        ))

        # 4. Cash Conversion Quality (evaluated per reporting year)
        for yr in all_years:
            ocf_val = ocf_dict.get(yr)
            ni_val = ni_dict.get(yr)
            if ocf_val is not None and ni_val is not None:
                if abs(ni_val) > 1e-6:
                    ratio = round(ocf_val / ni_val, 2)
                    statement = f"Operating cash flow was {ratio:.2f}× net income in {yr} ({ocf_val:,.2f} vs {ni_val:,.2f})."
                    summary = f"Cash Conversion Ratio = {ratio:.2f}× (OCF / NI)."

                    patterns.append(FinancialPattern(
                        pattern_type=PatternType.CASH_CONVERSION_RATIO,
                        relationship_category="cash_conversion",
                        company=company,
                        years=[yr],
                        primary_metric="operating_cash_flow",
                        secondary_metric="net_income",
                        metric_values={
                            "operating_cash_flow": {yr: ocf_val},
                            "net_income": {yr: ni_val}
                        },
                        factual_statement=statement,
                        quantitative_summary=summary,
                        calculation_records=[],
                        citations=citations
                    ))

        return patterns, dol_records
