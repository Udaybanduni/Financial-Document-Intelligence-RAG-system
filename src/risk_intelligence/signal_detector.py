"""
Deterministic Financial Risk Signal Detector (Stage 8)
======================================================
Identifies atomic financial risk signals across:
  - Top-line revenue contractions (mild and severe)
  - Operating and gross margin compression (mild and severe)
  - Operating income contraction, loss expansion, and profit downturns
  - Net income contraction, loss expansion, and profit downturns
  - Operating cash flow contraction and negative cash flow
  - Guarded cash conversion deficit (strictly when Net Income > 0)
  - Reinvestment overhang (R&D expanding while sales flat/declining)
  - Multi-year growth rate volatility (requiring min_intervals_for_volatility >= 3)

Guarantees:
  - Centralized thresholds: All analytical constants derived strictly from RiskIntelligenceThresholds.
  - Cash conversion ratio guard: CCR deficit detection is strictly valid only when Net Income > 0;
    non-positive earnings return structured 'undefined_negative_earnings_base' or 'undefined_zero_earnings_base'.
  - Volatility sample size guard: Requires at least 3 valid consecutive growth intervals (normally >= 4 years).
  - Pure Python determinism: Zero LLM arithmetic or subjective risk scoring.
"""

import math
from typing import List, Dict, Optional, Tuple, Any

try:
    from analytics.calculator import DeterministicAnalyticsCalculator, CalculationRecord
    from analytics.extractor import ExtractedFinancialValue
    from analytics.normalizer import FinancialNumberNormalizer
    from risk_intelligence.risk_types import (
        RiskIntelligenceThresholds,
        DEFAULT_RISK_THRESHOLDS,
        RiskSignalType,
        AtomicRiskSignal,
        CashConversionRecord,
        GrowthVolatilityRecord,
        RiskProvenance
    )
except ImportError:
    from src.analytics.calculator import DeterministicAnalyticsCalculator, CalculationRecord
    from src.analytics.extractor import ExtractedFinancialValue
    from src.analytics.normalizer import FinancialNumberNormalizer
    from src.risk_intelligence.risk_types import (
        RiskIntelligenceThresholds,
        DEFAULT_RISK_THRESHOLDS,
        RiskSignalType,
        AtomicRiskSignal,
        CashConversionRecord,
        GrowthVolatilityRecord,
        RiskProvenance
    )


class FinancialRiskSignalDetector:
    """
    Deterministic detector of atomic financial deterioration signals.
    """

    @classmethod
    def evaluate_cash_conversion(
        cls,
        net_income: float,
        operating_cash_flow: float,
        financial_year: int,
        thresholds: Optional[RiskIntelligenceThresholds] = None
    ) -> CashConversionRecord:
        """
        Evaluates Cash Conversion Ratio (OCF / NI) with mandatory non-positive earnings guards.
        Guards:
          - NI < 0 -> status='undefined_negative_earnings_base', is_deficit=False
          - abs(NI) <= 1e-6 -> status='undefined_zero_earnings_base', is_deficit=False
          - NI > 0 -> status='valid_positive_earnings', ratio computed, is_deficit checked
        """
        if thresholds is None:
            thresholds = DEFAULT_RISK_THRESHOLDS

        # 1. Zero earnings base guard
        if abs(net_income) <= 1e-6:
            return CashConversionRecord(
                financial_year=financial_year,
                net_income=net_income,
                operating_cash_flow=operating_cash_flow,
                ratio=None,
                status="undefined_zero_earnings_base",
                is_deficit=False,
                explanation=f"Cannot compute cash conversion ratio for {financial_year}: net income is zero."
            )

        # 2. Negative earnings base guard (Correction #1)
        if net_income < 0:
            return CashConversionRecord(
                financial_year=financial_year,
                net_income=net_income,
                operating_cash_flow=operating_cash_flow,
                ratio=None,
                status="undefined_negative_earnings_base",
                is_deficit=False,
                explanation=(
                    f"Cash conversion ratio is undefined for {financial_year} due to negative net income "
                    f"({net_income:,.2f}). Negative earnings are evaluated via loss/downturn signals."
                )
            )

        # 3. Valid positive earnings base
        ratio = round(operating_cash_flow / net_income, 2)
        is_deficit = (
            operating_cash_flow < 0 or ratio < thresholds.cash_conversion_deficit_threshold
        )
        if is_deficit:
            explanation = (
                f"Cash conversion deficit in {financial_year}: operating cash flow ({operating_cash_flow:,.2f}) "
                f"was {ratio:.2f}× net income ({net_income:,.2f}), below the {thresholds.cash_conversion_deficit_threshold:.2f}× threshold."
            )
        else:
            explanation = (
                f"Cash conversion in {financial_year} was {ratio:.2f}× net income ({operating_cash_flow:,.2f} vs {net_income:,.2f})."
            )

        return CashConversionRecord(
            financial_year=financial_year,
            net_income=net_income,
            operating_cash_flow=operating_cash_flow,
            ratio=ratio,
            status="valid_positive_earnings",
            is_deficit=is_deficit,
            explanation=explanation
        )

    @classmethod
    def evaluate_growth_volatility(
        cls,
        annual_growth_rates: Dict[int, float],
        metric_name: str = "revenue",
        thresholds: Optional[RiskIntelligenceThresholds] = None
    ) -> GrowthVolatilityRecord:
        """
        Evaluates multi-year growth rate standard deviation.
        Guards:
          - Requires at least min_intervals_for_volatility = 3 consecutive annual intervals.
        """
        if thresholds is None:
            thresholds = DEFAULT_RISK_THRESHOLDS

        consecutive_count = len(annual_growth_rates)
        if consecutive_count < thresholds.min_intervals_for_volatility:
            return GrowthVolatilityRecord(
                metric_name=metric_name,
                consecutive_intervals_count=consecutive_count,
                annual_growth_rates=annual_growth_rates,
                mean_growth_rate=None,
                sigma_growth=None,
                status="insufficient_sample_size",
                is_volatile=False,
                explanation=(
                    f"Volatility calculation requires at least {thresholds.min_intervals_for_volatility} consecutive "
                    f"annual growth intervals; only {consecutive_count} provided."
                )
            )

        rates = list(annual_growth_rates.values())
        mean_g = sum(rates) / len(rates)
        variance = sum((r - mean_g) ** 2 for r in rates) / (len(rates) - 1)
        sigma = math.sqrt(variance)
        sigma_rounded = round(sigma, 2)
        mean_rounded = round(mean_g, 2)

        has_negative_year = any(r <= -thresholds.revenue_contraction_epsilon for r in rates)
        is_volatile = sigma >= thresholds.growth_volatility_sigma_threshold and has_negative_year

        if is_volatile:
            explanation = (
                f"High growth rate volatility for {metric_name} across {consecutive_count} consecutive intervals: "
                f"standard deviation = {sigma_rounded:.2f} pp (threshold = {thresholds.growth_volatility_sigma_threshold:.1f} pp), "
                f"with observed annual contractions."
            )
        else:
            explanation = (
                f"Growth rate volatility for {metric_name} across {consecutive_count} intervals: "
                f"standard deviation = {sigma_rounded:.2f} pp."
            )

        return GrowthVolatilityRecord(
            metric_name=metric_name,
            consecutive_intervals_count=consecutive_count,
            annual_growth_rates=annual_growth_rates,
            mean_growth_rate=mean_rounded,
            sigma_growth=sigma_rounded,
            status="valid_calculated",
            is_volatile=is_volatile,
            explanation=explanation
        )

    @classmethod
    def detect_signals_for_company(
        cls,
        company: str,
        metrics_by_year: Dict[str, Dict[int, float]],
        provenance_by_year_metric: Optional[Dict[Tuple[str, int], Dict[str, Any]]] = None,
        thresholds: Optional[RiskIntelligenceThresholds] = None
    ) -> List[AtomicRiskSignal]:
        """
        Detects all atomic financial risk signals for a single company across reporting years.
        metrics_by_year: canonical_metric_name -> {financial_year: float_value}
        """
        if thresholds is None:
            thresholds = DEFAULT_RISK_THRESHOLDS
        if provenance_by_year_metric is None:
            provenance_by_year_metric = {}

        signals: List[AtomicRiskSignal] = []

        rev_dict = metrics_by_year.get("revenue", {})
        oi_dict = metrics_by_year.get("operating_income", {})
        ni_dict = metrics_by_year.get("net_income", {})
        ocf_dict = metrics_by_year.get("operating_cash_flow", {})
        rd_dict = metrics_by_year.get("research_and_development", {})
        om_dict = metrics_by_year.get("operating_margin", {})

        all_years = sorted(set(
            list(rev_dict.keys()) + list(oi_dict.keys()) + list(ni_dict.keys()) +
            list(ocf_dict.keys()) + list(rd_dict.keys()) + list(om_dict.keys())
        ))

        # Helper to get provenance
        def get_prov(m_name: str, yr: int) -> List[Dict[str, Any]]:
            p = provenance_by_year_metric.get((m_name, yr))
            return [p] if p else []

        # 1. Consecutive-Year Evaluations
        rev_annual_growth: Dict[int, float] = {}

        for i in range(1, len(all_years)):
            y_prev = all_years[i - 1]
            y_curr = all_years[i]
            if y_curr - y_prev != 1:
                continue

            # A. Revenue Contraction
            rev_p, rev_c = rev_dict.get(y_prev), rev_dict.get(y_curr)
            if rev_p is not None and rev_c is not None and abs(rev_p) > 1e-6:
                diff_rev = rev_c - rev_p
                g_rev = (diff_rev / abs(rev_p)) * 100.0
                g_rev_r = round(g_rev, 2)
                rev_annual_growth[y_curr] = g_rev_r

                rev_calc = DeterministicAnalyticsCalculator.calculate_yoy_growth(
                    val_prior=rev_p, val_current=rev_c, year_prior=y_prev, year_current=y_curr
                )

                if g_rev_r <= -thresholds.revenue_severe_contraction_threshold:
                    signals.append(AtomicRiskSignal(
                        signal_type=RiskSignalType.REVENUE_SEVERE_CONTRACTION,
                        company=company,
                        financial_year=y_curr,
                        prior_year=y_prev,
                        metric_name="revenue",
                        metric_value=rev_c,
                        prior_value=rev_p,
                        unit="USD",
                        delta_value=diff_rev,
                        delta_percentage=g_rev_r,
                        delta_bps=None,
                        threshold_applied=-thresholds.revenue_severe_contraction_threshold,
                        factual_statement=f"Severe revenue contraction of {g_rev_r:+.2f}% in FY{y_curr} ({rev_p:,.2f} -> {rev_c:,.2f}).",
                        calculation_records=[rev_calc],
                        provenance=get_prov("revenue", y_curr)
                    ))
                elif g_rev_r <= -thresholds.revenue_contraction_epsilon:
                    signals.append(AtomicRiskSignal(
                        signal_type=RiskSignalType.REVENUE_CONTRACTION,
                        company=company,
                        financial_year=y_curr,
                        prior_year=y_prev,
                        metric_name="revenue",
                        metric_value=rev_c,
                        prior_value=rev_p,
                        unit="USD",
                        delta_value=diff_rev,
                        delta_percentage=g_rev_r,
                        delta_bps=None,
                        threshold_applied=-thresholds.revenue_contraction_epsilon,
                        factual_statement=f"Revenue contraction of {g_rev_r:+.2f}% in FY{y_curr} ({rev_p:,.2f} -> {rev_c:,.2f}).",
                        calculation_records=[rev_calc],
                        provenance=get_prov("revenue", y_curr)
                    ))

            # B. Operating Margin Compression
            om_p, om_c = om_dict.get(y_prev), om_dict.get(y_curr)
            if om_p is None and rev_p and oi_dict.get(y_prev) and rev_p > 0:
                om_p = round((oi_dict[y_prev] / rev_p) * 100.0, 2)
            if om_c is None and rev_c and oi_dict.get(y_curr) and rev_c > 0:
                om_c = round((oi_dict[y_curr] / rev_c) * 100.0, 2)

            if om_p is not None and om_c is not None:
                delta_m = round(om_c - om_p, 2)
                delta_bps = round(delta_m * 100.0, 0)
                m_calc = DeterministicAnalyticsCalculator.calculate_absolute_change(
                    val_prior=om_p, val_current=om_c, year_prior=y_prev, year_current=y_curr, unit_label="%"
                )

                if delta_bps <= -thresholds.margin_severe_compression_bps:
                    signals.append(AtomicRiskSignal(
                        signal_type=RiskSignalType.MARGIN_SEVERE_COMPRESSION,
                        company=company,
                        financial_year=y_curr,
                        prior_year=y_prev,
                        metric_name="operating_margin",
                        metric_value=om_c,
                        prior_value=om_p,
                        unit="%",
                        delta_value=delta_m,
                        delta_percentage=None,
                        delta_bps=delta_bps,
                        threshold_applied=-thresholds.margin_severe_compression_bps,
                        factual_statement=f"Severe operating margin compression of {abs(delta_bps):.0f} bps in FY{y_curr} ({om_p:.2f}% -> {om_c:.2f}%).",
                        calculation_records=[m_calc],
                        provenance=get_prov("operating_margin", y_curr)
                    ))
                elif delta_bps <= -thresholds.margin_compression_threshold_bps:
                    signals.append(AtomicRiskSignal(
                        signal_type=RiskSignalType.MARGIN_COMPRESSION,
                        company=company,
                        financial_year=y_curr,
                        prior_year=y_prev,
                        metric_name="operating_margin",
                        metric_value=om_c,
                        prior_value=om_p,
                        unit="%",
                        delta_value=delta_m,
                        delta_percentage=None,
                        delta_bps=delta_bps,
                        threshold_applied=-thresholds.margin_compression_threshold_bps,
                        factual_statement=f"Operating margin compression of {abs(delta_bps):.0f} bps in FY{y_curr} ({om_p:.2f}% -> {om_c:.2f}%).",
                        calculation_records=[m_calc],
                        provenance=get_prov("operating_margin", y_curr)
                    ))

            # C. Operating Income Deterioration
            oi_p, oi_c = oi_dict.get(y_prev), oi_dict.get(y_curr)
            if oi_p is not None and oi_c is not None:
                # Downturn into loss
                if oi_p > 0 and oi_c < 0:
                    signals.append(AtomicRiskSignal(
                        signal_type=RiskSignalType.OPERATING_PROFIT_DOWNTURN,
                        company=company,
                        financial_year=y_curr,
                        prior_year=y_prev,
                        metric_name="operating_income",
                        metric_value=oi_c,
                        prior_value=oi_p,
                        unit="USD",
                        delta_value=oi_c - oi_p,
                        delta_percentage=None,
                        delta_bps=None,
                        threshold_applied=0.0,
                        factual_statement=f"Operating profit downturn into operating loss in FY{y_curr} ({oi_p:,.2f} -> {oi_c:,.2f}).",
                        calculation_records=[],
                        provenance=get_prov("operating_income", y_curr)
                    ))
                # Loss expansion
                elif oi_p < 0 and oi_c < oi_p:
                    signals.append(AtomicRiskSignal(
                        signal_type=RiskSignalType.OPERATING_LOSS_EXPANSION,
                        company=company,
                        financial_year=y_curr,
                        prior_year=y_prev,
                        metric_name="operating_income",
                        metric_value=oi_c,
                        prior_value=oi_p,
                        unit="USD",
                        delta_value=oi_c - oi_p,
                        delta_percentage=None,
                        delta_bps=None,
                        threshold_applied=0.0,
                        factual_statement=f"Operating loss expansion in FY{y_curr} (loss widened from {oi_p:,.2f} to {oi_c:,.2f}).",
                        calculation_records=[],
                        provenance=get_prov("operating_income", y_curr)
                    ))
                # Percentage contraction
                elif abs(oi_p) > 1e-6 and oi_p > 0 and oi_c > 0:
                    g_oi = ((oi_c - oi_p) / oi_p) * 100.0
                    g_oi_r = round(g_oi, 2)
                    if g_oi_r <= -thresholds.profit_contraction_epsilon:
                        oi_calc = DeterministicAnalyticsCalculator.calculate_yoy_growth(
                            val_prior=oi_p, val_current=oi_c, year_prior=y_prev, year_current=y_curr
                        )
                        signals.append(AtomicRiskSignal(
                            signal_type=RiskSignalType.OPERATING_INCOME_CONTRACTION,
                            company=company,
                            financial_year=y_curr,
                            prior_year=y_prev,
                            metric_name="operating_income",
                            metric_value=oi_c,
                            prior_value=oi_p,
                            unit="USD",
                            delta_value=oi_c - oi_p,
                            delta_percentage=g_oi_r,
                            delta_bps=None,
                            threshold_applied=-thresholds.profit_contraction_epsilon,
                            factual_statement=f"Operating income contraction of {g_oi_r:+.2f}% in FY{y_curr} ({oi_p:,.2f} -> {oi_c:,.2f}).",
                            calculation_records=[oi_calc],
                            provenance=get_prov("operating_income", y_curr)
                        ))

            # D. Net Income Deterioration
            ni_p, ni_c = ni_dict.get(y_prev), ni_dict.get(y_curr)
            if ni_p is not None and ni_c is not None:
                if ni_p > 0 and ni_c < 0:
                    signals.append(AtomicRiskSignal(
                        signal_type=RiskSignalType.NET_PROFIT_DOWNTURN,
                        company=company,
                        financial_year=y_curr,
                        prior_year=y_prev,
                        metric_name="net_income",
                        metric_value=ni_c,
                        prior_value=ni_p,
                        unit="USD",
                        delta_value=ni_c - ni_p,
                        delta_percentage=None,
                        delta_bps=None,
                        threshold_applied=0.0,
                        factual_statement=f"Net profit downturn into net loss in FY{y_curr} ({ni_p:,.2f} -> {ni_c:,.2f}).",
                        calculation_records=[],
                        provenance=get_prov("net_income", y_curr)
                    ))
                elif ni_p < 0 and ni_c < ni_p:
                    signals.append(AtomicRiskSignal(
                        signal_type=RiskSignalType.NET_LOSS_EXPANSION,
                        company=company,
                        financial_year=y_curr,
                        prior_year=y_prev,
                        metric_name="net_income",
                        metric_value=ni_c,
                        prior_value=ni_p,
                        unit="USD",
                        delta_value=ni_c - ni_p,
                        delta_percentage=None,
                        delta_bps=None,
                        threshold_applied=0.0,
                        factual_statement=f"Net loss expansion in FY{y_curr} (net loss widened from {ni_p:,.2f} to {ni_c:,.2f}).",
                        calculation_records=[],
                        provenance=get_prov("net_income", y_curr)
                    ))
                elif abs(ni_p) > 1e-6 and ni_p > 0 and ni_c > 0:
                    g_ni = ((ni_c - ni_p) / ni_p) * 100.0
                    g_ni_r = round(g_ni, 2)
                    if g_ni_r <= -thresholds.profit_contraction_epsilon:
                        ni_calc = DeterministicAnalyticsCalculator.calculate_yoy_growth(
                            val_prior=ni_p, val_current=ni_c, year_prior=y_prev, year_current=y_curr
                        )
                        signals.append(AtomicRiskSignal(
                            signal_type=RiskSignalType.NET_INCOME_CONTRACTION,
                            company=company,
                            financial_year=y_curr,
                            prior_year=y_prev,
                            metric_name="net_income",
                            metric_value=ni_c,
                            prior_value=ni_p,
                            unit="USD",
                            delta_value=ni_c - ni_p,
                            delta_percentage=g_ni_r,
                            delta_bps=None,
                            threshold_applied=-thresholds.profit_contraction_epsilon,
                            factual_statement=f"Net income contraction of {g_ni_r:+.2f}% in FY{y_curr} ({ni_p:,.2f} -> {ni_c:,.2f}).",
                            calculation_records=[ni_calc],
                            provenance=get_prov("net_income", y_curr)
                        ))

            # E. Operating Cash Flow Contraction
            ocf_p, ocf_c = ocf_dict.get(y_prev), ocf_dict.get(y_curr)
            if ocf_p is not None and ocf_c is not None and abs(ocf_p) > 1e-6 and ocf_p > 0 and ocf_c > 0:
                g_ocf = ((ocf_c - ocf_p) / ocf_p) * 100.0
                g_ocf_r = round(g_ocf, 2)
                if g_ocf_r <= -thresholds.cash_flow_contraction_epsilon:
                    ocf_calc = DeterministicAnalyticsCalculator.calculate_yoy_growth(
                        val_prior=ocf_p, val_current=ocf_c, year_prior=y_prev, year_current=y_curr
                    )
                    signals.append(AtomicRiskSignal(
                        signal_type=RiskSignalType.OPERATING_CASH_FLOW_CONTRACTION,
                        company=company,
                        financial_year=y_curr,
                        prior_year=y_prev,
                        metric_name="operating_cash_flow",
                        metric_value=ocf_c,
                        prior_value=ocf_p,
                        unit="USD",
                        delta_value=ocf_c - ocf_p,
                        delta_percentage=g_ocf_r,
                        delta_bps=None,
                        threshold_applied=-thresholds.cash_flow_contraction_epsilon,
                        factual_statement=f"Operating cash flow contraction of {g_ocf_r:+.2f}% in FY{y_curr} ({ocf_p:,.2f} -> {ocf_c:,.2f}).",
                        calculation_records=[ocf_calc],
                        provenance=get_prov("operating_cash_flow", y_curr)
                    ))

            # F. Reinvestment Overhang (R&D growing while revenue flat/declining)
            rd_p, rd_c = rd_dict.get(y_prev), rd_dict.get(y_curr)
            if rev_p is not None and rev_c is not None and rd_p is not None and rd_c is not None:
                if abs(rev_p) > 1e-6 and abs(rd_p) > 1e-6:
                    g_rev_val = ((rev_c - rev_p) / abs(rev_p)) * 100.0
                    g_rd_val = ((rd_c - rd_p) / abs(rd_p)) * 100.0
                    if g_rev_val <= 0.0 and g_rd_val >= thresholds.rd_growth_overhang_threshold:
                        signals.append(AtomicRiskSignal(
                            signal_type=RiskSignalType.REINVESTMENT_OVERHANG,
                            company=company,
                            financial_year=y_curr,
                            prior_year=y_prev,
                            metric_name="research_and_development",
                            metric_value=rd_c,
                            prior_value=rd_p,
                            unit="USD",
                            delta_value=rd_c - rd_p,
                            delta_percentage=round(g_rd_val, 2),
                            delta_bps=None,
                            threshold_applied=thresholds.rd_growth_overhang_threshold,
                            factual_statement=(
                                f"Reinvestment overhang in FY{y_curr}: R&D spending expanded {g_rd_val:+.2f}% "
                                f"while revenue changed {g_rev_val:+.2f}%."
                            ),
                            calculation_records=[],
                            provenance=get_prov("research_and_development", y_curr)
                        ))

        # 2. Point-in-Time Single-Year Signals (Negative OCF, Guarded CCR)
        for yr in all_years:
            ocf_val = ocf_dict.get(yr)
            ni_val = ni_dict.get(yr)

            # Negative operating cash flow
            if ocf_val is not None and ocf_val < 0:
                signals.append(AtomicRiskSignal(
                    signal_type=RiskSignalType.NEGATIVE_OPERATING_CASH_FLOW,
                    company=company,
                    financial_year=yr,
                    prior_year=None,
                    metric_name="operating_cash_flow",
                    metric_value=ocf_val,
                    prior_value=None,
                    unit="USD",
                    delta_value=None,
                    delta_percentage=None,
                    delta_bps=None,
                    threshold_applied=0.0,
                    factual_statement=f"Negative operating cash flow of {ocf_val:,.2f} in FY{yr}.",
                    calculation_records=[],
                    provenance=get_prov("operating_cash_flow", yr)
                ))

            # Guarded Cash Conversion Deficit (strictly when NI > 0)
            if ocf_val is not None and ni_val is not None:
                ccr_record = cls.evaluate_cash_conversion(
                    net_income=ni_val,
                    operating_cash_flow=ocf_val,
                    financial_year=yr,
                    thresholds=thresholds
                )
                if ccr_record.is_deficit:
                    signals.append(AtomicRiskSignal(
                        signal_type=RiskSignalType.CASH_CONVERSION_DEFICIT,
                        company=company,
                        financial_year=yr,
                        prior_year=None,
                        metric_name="operating_cash_flow",
                        metric_value=ocf_val,
                        prior_value=ni_val,
                        unit="ratio",
                        delta_value=None,
                        delta_percentage=None,
                        delta_bps=None,
                        threshold_applied=thresholds.cash_conversion_deficit_threshold,
                        factual_statement=ccr_record.explanation,
                        calculation_records=[],
                        provenance=get_prov("operating_cash_flow", yr) + get_prov("net_income", yr)
                    ))

        # 3. Growth Volatility Signal (requiring min_intervals_for_volatility >= 3)
        if len(rev_annual_growth) >= thresholds.min_intervals_for_volatility:
            vol_record = cls.evaluate_growth_volatility(
                annual_growth_rates=rev_annual_growth,
                metric_name="revenue",
                thresholds=thresholds
            )
            if vol_record.is_volatile and vol_record.sigma_growth is not None:
                latest_yr = max(rev_annual_growth.keys())
                signals.append(AtomicRiskSignal(
                    signal_type=RiskSignalType.GROWTH_VOLATILITY,
                    company=company,
                    financial_year=latest_yr,
                    prior_year=None,
                    metric_name="revenue",
                    metric_value=vol_record.sigma_growth,
                    prior_value=vol_record.mean_growth_rate,
                    unit="percentage_points",
                    delta_value=None,
                    delta_percentage=None,
                    delta_bps=None,
                    threshold_applied=thresholds.growth_volatility_sigma_threshold,
                    factual_statement=vol_record.explanation,
                    calculation_records=[],
                    provenance=get_prov("revenue", latest_yr)
                ))

        return signals
