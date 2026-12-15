"""
Deterministic Composite Risk Pattern & Severity Analyzer (Stage 8)
===================================================================
Identifies cross-metric financial interaction patterns and assigns
deterministic signal-aggregation categories:
  - Triple-statement contraction (Revenue + OI + OCF contracting)
  - Margin squeeze compound pattern (flat/growing revenue with severe margin & profit compression)
  - Profit-to-cash disconnect (positive net income with negative operating cash flow)
  - Cost stickiness deleveraging (sales contracting while R&D expenses expand)
  - Deterministic severity tier assignment (Tier 1 Monitored, Tier 2 Elevated, Tier 3 Compound)

Guarantees:
  - Centralized thresholds: Derived strictly from RiskIntelligenceThresholds (including revenue_flat_epsilon).
  - Neutral signal-aggregation framing: Tiers describe observed combinations of factual signals;
    strictly never represented as default probabilities, distress scores, or subjective ratings.
  - Aggregated audit provenance: Combines source evidence across all contributing financial metrics.
"""

from typing import List, Dict, Optional, Tuple, Any

try:
    from analytics.calculator import CalculationRecord
    from risk_intelligence.risk_types import (
        RiskIntelligenceThresholds,
        DEFAULT_RISK_THRESHOLDS,
        RiskSignalType,
        CompositeRiskType,
        RiskSeverityTier,
        AtomicRiskSignal,
        CompositeRiskPattern
    )
except ImportError:
    from src.analytics.calculator import CalculationRecord
    from src.risk_intelligence.risk_types import (
        RiskIntelligenceThresholds,
        DEFAULT_RISK_THRESHOLDS,
        RiskSignalType,
        CompositeRiskType,
        RiskSeverityTier,
        AtomicRiskSignal,
        CompositeRiskPattern
    )


class CompositeRiskAnalyzer:
    """
    Deterministic analyzer of multi-metric compound risk interactions and neutral severity tiers.
    """

    @classmethod
    def detect_composite_patterns(
        cls,
        company: str,
        financial_year: int,
        active_signals: List[AtomicRiskSignal],
        metrics_by_year: Dict[str, Dict[int, float]],
        thresholds: Optional[RiskIntelligenceThresholds] = None
    ) -> List[CompositeRiskPattern]:
        """
        Detects compound interactions among active signals and raw metric deltas for a specific fiscal year.
        """
        if thresholds is None:
            thresholds = DEFAULT_RISK_THRESHOLDS

        composites: List[CompositeRiskPattern] = []

        # Filter signals active in the target financial year
        year_signals = [s for s in active_signals if s.financial_year == financial_year]
        signal_types = {s.signal_type for s in year_signals}

        # Helper to gather contributing calculation records and provenance
        def gather_artifacts(contributing_types: List[RiskSignalType]) -> Tuple[List[CalculationRecord], List[Dict[str, Any]]]:
            calcs: List[CalculationRecord] = []
            prov: List[Dict[str, Any]] = []
            for s in year_signals:
                if s.signal_type in contributing_types:
                    calcs.extend(s.calculation_records)
                    prov.extend(s.provenance)
            return calcs, prov

        # Metric lookups
        rev_dict = metrics_by_year.get("revenue", {})
        oi_dict = metrics_by_year.get("operating_income", {})
        ni_dict = metrics_by_year.get("net_income", {})
        ocf_dict = metrics_by_year.get("operating_cash_flow", {})
        rd_dict = metrics_by_year.get("research_and_development", {})

        prior_year = financial_year - 1
        has_consecutive_prior = prior_year in rev_dict or prior_year in oi_dict or prior_year in ocf_dict

        # 1. TRIPLE_STATEMENT_CONTRACTION
        has_rev_contraction = any(
            s.signal_type in [RiskSignalType.REVENUE_CONTRACTION, RiskSignalType.REVENUE_SEVERE_CONTRACTION]
            for s in year_signals
        )
        has_oi_contraction = any(
            s.signal_type in [
                RiskSignalType.OPERATING_INCOME_CONTRACTION,
                RiskSignalType.OPERATING_LOSS_EXPANSION,
                RiskSignalType.OPERATING_PROFIT_DOWNTURN
            ]
            for s in year_signals
        )
        has_ocf_contraction = any(
            s.signal_type in [
                RiskSignalType.OPERATING_CASH_FLOW_CONTRACTION,
                RiskSignalType.NEGATIVE_OPERATING_CASH_FLOW
            ]
            for s in year_signals
        )

        if has_rev_contraction and has_oi_contraction and has_ocf_contraction:
            calcs, prov = gather_artifacts([
                RiskSignalType.REVENUE_CONTRACTION,
                RiskSignalType.REVENUE_SEVERE_CONTRACTION,
                RiskSignalType.OPERATING_INCOME_CONTRACTION,
                RiskSignalType.OPERATING_LOSS_EXPANSION,
                RiskSignalType.OPERATING_PROFIT_DOWNTURN,
                RiskSignalType.OPERATING_CASH_FLOW_CONTRACTION,
                RiskSignalType.NEGATIVE_OPERATING_CASH_FLOW
            ])
            composites.append(CompositeRiskPattern(
                composite_type=CompositeRiskType.TRIPLE_STATEMENT_CONTRACTION,
                company=company,
                financial_year=financial_year,
                contributing_signals=[
                    RiskSignalType.REVENUE_CONTRACTION,
                    RiskSignalType.OPERATING_INCOME_CONTRACTION,
                    RiskSignalType.OPERATING_CASH_FLOW_CONTRACTION
                ],
                metrics_involved=["revenue", "operating_income", "operating_cash_flow"],
                factual_description=(
                    f"Triple-statement contraction in FY{financial_year}: top-line revenue, operating income, "
                    f"and operating cash flow all contracted simultaneously."
                ),
                quantitative_justification="Revenue decline AND Operating income decline AND Operating cash flow decline observed.",
                severity_tier=RiskSeverityTier.TIER_3_COMPOUND,
                calculation_records=calcs,
                provenance=prov
            ))

        # 2. MARGIN_SQUEEZE_COMPOUND (Correction #2)
        # Revenue growth >= -revenue_flat_epsilon (>= -1.0%)
        # AND Operating margin compression >= margin_severe_compression_bps (delta_bps <= -150)
        # AND Operating income growth <= -profit_contraction_epsilon (<= -1.0%)
        rev_p, rev_c = rev_dict.get(prior_year), rev_dict.get(financial_year)
        oi_p, oi_c = oi_dict.get(prior_year), oi_dict.get(financial_year)

        has_severe_margin_compression = any(
            s.signal_type == RiskSignalType.MARGIN_SEVERE_COMPRESSION for s in year_signals
        )

        if rev_p and rev_c and abs(rev_p) > 1e-6 and has_severe_margin_compression and has_oi_contraction:
            g_rev = ((rev_c - rev_p) / abs(rev_p)) * 100.0
            # Condition: g_rev >= -revenue_flat_epsilon
            if g_rev >= -thresholds.revenue_flat_epsilon:
                calcs, prov = gather_artifacts([
                    RiskSignalType.MARGIN_SEVERE_COMPRESSION,
                    RiskSignalType.OPERATING_INCOME_CONTRACTION
                ])
                composites.append(CompositeRiskPattern(
                    composite_type=CompositeRiskType.MARGIN_SQUEEZE_COMPOUND,
                    company=company,
                    financial_year=financial_year,
                    contributing_signals=[
                        RiskSignalType.MARGIN_SEVERE_COMPRESSION,
                        RiskSignalType.OPERATING_INCOME_CONTRACTION
                    ],
                    metrics_involved=["revenue", "operating_margin", "operating_income"],
                    factual_description=(
                        f"Compound margin squeeze in FY{financial_year}: top-line revenue was flat or growing "
                        f"({g_rev:+.2f}% >= -{thresholds.revenue_flat_epsilon:.1f}%), while operating margin compressed "
                        f"by >= {thresholds.margin_severe_compression_bps:.0f} bps and operating income declined."
                    ),
                    quantitative_justification=(
                        f"Revenue Growth ({g_rev:+.2f}%) >= -{thresholds.revenue_flat_epsilon:.1f}% "
                        f"with severe margin compression and contracting operating income."
                    ),
                    severity_tier=RiskSeverityTier.TIER_2_ELEVATED,
                    calculation_records=calcs,
                    provenance=prov
                ))

        # 3. PROFIT_CASH_DISCONNECT
        # Positive Net Income with negative OCF, or cash conversion deficit
        ni_curr = ni_dict.get(financial_year)
        ocf_curr = ocf_dict.get(financial_year)

        if ni_curr is not None and ocf_curr is not None:
            if ni_curr > 0 and ocf_curr < 0:
                calcs, prov = gather_artifacts([
                    RiskSignalType.NEGATIVE_OPERATING_CASH_FLOW,
                    RiskSignalType.CASH_CONVERSION_DEFICIT
                ])
                composites.append(CompositeRiskPattern(
                    composite_type=CompositeRiskType.PROFIT_CASH_DISCONNECT,
                    company=company,
                    financial_year=financial_year,
                    contributing_signals=[
                        RiskSignalType.NEGATIVE_OPERATING_CASH_FLOW,
                        RiskSignalType.CASH_CONVERSION_DEFICIT
                    ],
                    metrics_involved=["net_income", "operating_cash_flow"],
                    factual_description=(
                        f"Profit-cash disconnect in FY{financial_year}: company reported positive net income "
                        f"({ni_curr:,.2f}) alongside negative operating cash flow ({ocf_curr:,.2f})."
                    ),
                    quantitative_justification="Net Income > 0 alongside Operating Cash Flow < 0.",
                    severity_tier=RiskSeverityTier.TIER_3_COMPOUND,
                    calculation_records=calcs,
                    provenance=prov
                ))

        # 4. COST_STICKINESS_DELEVERAGING
        # Revenue contracting while R&D overhang is active
        has_rd_overhang = any(s.signal_type == RiskSignalType.REINVESTMENT_OVERHANG for s in year_signals)
        if has_rev_contraction and has_rd_overhang:
            calcs, prov = gather_artifacts([
                RiskSignalType.REVENUE_CONTRACTION,
                RiskSignalType.REINVESTMENT_OVERHANG
            ])
            composites.append(CompositeRiskPattern(
                composite_type=CompositeRiskType.COST_STICKINESS_DELEVERAGING,
                company=company,
                financial_year=financial_year,
                contributing_signals=[
                    RiskSignalType.REVENUE_CONTRACTION,
                    RiskSignalType.REINVESTMENT_OVERHANG
                ],
                metrics_involved=["revenue", "research_and_development"],
                factual_description=(
                    f"Cost stickiness deleveraging in FY{financial_year}: top-line revenue contracted "
                    f"while R&D expenditures expanded by >= {thresholds.rd_growth_overhang_threshold:.1f}%."
                ),
                quantitative_justification="Revenue Contraction AND R&D Overhang observed.",
                severity_tier=RiskSeverityTier.TIER_2_ELEVATED,
                calculation_records=calcs,
                provenance=prov
            ))

        return composites

    @classmethod
    def assign_severity_tier(
        cls,
        active_signals: List[AtomicRiskSignal],
        composite_patterns: List[CompositeRiskPattern],
        has_persistent_signal: bool = False
    ) -> Optional[RiskSeverityTier]:
        """
        Determines the signal-aggregation tier based strictly on observed combinations.
        Never represents a financial distress probability or default prediction.
        """
        if not active_signals and not composite_patterns:
            return None

        # 1. Tier 3 Compound (Multi-statement contraction, profit-cash disconnect, or loss expansion)
        has_tier_3_composite = any(cp.severity_tier == RiskSeverityTier.TIER_3_COMPOUND for cp in composite_patterns)
        has_loss_downturn = any(
            s.signal_type in [
                RiskSignalType.OPERATING_LOSS_EXPANSION,
                RiskSignalType.OPERATING_PROFIT_DOWNTURN,
                RiskSignalType.NET_LOSS_EXPANSION,
                RiskSignalType.NET_PROFIT_DOWNTURN
            ]
            for s in active_signals
        )
        has_severe_rev_with_margin = (
            any(s.signal_type == RiskSignalType.REVENUE_SEVERE_CONTRACTION for s in active_signals)
            and any(s.signal_type in [RiskSignalType.MARGIN_COMPRESSION, RiskSignalType.MARGIN_SEVERE_COMPRESSION] for s in active_signals)
        )

        if has_tier_3_composite or has_loss_downturn or has_severe_rev_with_margin:
            return RiskSeverityTier.TIER_3_COMPOUND

        # 2. Tier 2 Elevated (Persistent signal, severe margin compression, composite pattern, or >= 2 active signals)
        has_severe_margin = any(s.signal_type == RiskSignalType.MARGIN_SEVERE_COMPRESSION for s in active_signals)
        has_composite = bool(composite_patterns)

        if has_persistent_signal or has_severe_margin or has_composite or len(active_signals) >= 2:
            return RiskSeverityTier.TIER_2_ELEVATED

        # 3. Tier 1 Monitored (Isolated single atomic signal)
        if len(active_signals) == 1:
            return RiskSeverityTier.TIER_1_MONITORED

        return None
