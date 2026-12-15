"""
Cross-Company Risk Incidence Benchmarker (Stage 8)
==================================================
Assembles an auditable RiskIncidenceComparison across peer cohorts:
  - Strict company isolation during signal extraction and evaluation
  - Synchronized reporting window alignment
  - Transparent reporting coverage tracking (preventing missing disclosures from appearing safer)
  - Neutral cohort ordering explicitly titled:
    'ranking by observed risk-signal incidence within the evaluated cohort'
  - Auditable incidence matrix with full provenance preservation

Guarantees:
  - Neutral non-alarmist framing: Strictly never represents an absolute ranking of financial safety,
    distress probability, default risk, or overall company health.
  - Complete company isolation: Peer evidence is never merged or cross-pollinated.
"""

from typing import List, Dict, Optional, Tuple, Any

try:
    from risk_intelligence.risk_types import (
        RiskIntelligenceThresholds,
        DEFAULT_RISK_THRESHOLDS,
        RiskSeverityTier,
        AtomicRiskSignal,
        CompanyRiskProfile,
        RiskIncidenceComparison
    )
    from risk_intelligence.signal_detector import FinancialRiskSignalDetector
    from risk_intelligence.persistence_analyzer import RiskPersistenceAnalyzer
    from risk_intelligence.composite_analyzer import CompositeRiskAnalyzer
except ImportError:
    from src.risk_intelligence.risk_types import (
        RiskIntelligenceThresholds,
        DEFAULT_RISK_THRESHOLDS,
        RiskSeverityTier,
        AtomicRiskSignal,
        CompanyRiskProfile,
        RiskIncidenceComparison
    )
    from src.risk_intelligence.signal_detector import FinancialRiskSignalDetector
    from src.risk_intelligence.persistence_analyzer import RiskPersistenceAnalyzer
    from src.risk_intelligence.composite_analyzer import CompositeRiskAnalyzer


class CrossCompanyRiskBenchmarker:
    """
    Deterministic benchmarker of risk-signal incidence across peer cohorts.
    """

    @classmethod
    def compare_cohort_risk(
        cls,
        company_metrics: Dict[str, Dict[str, Dict[int, float]]],
        cohort_name: str = "Peer Group",
        target_years: Optional[List[int]] = None,
        thresholds: Optional[RiskIntelligenceThresholds] = None
    ) -> RiskIncidenceComparison:
        """
        Constructs an auditable RiskIncidenceComparison across multiple companies.
        company_metrics: company_name -> canonical_metric_name -> {year: float_value}
        """
        if thresholds is None:
            thresholds = DEFAULT_RISK_THRESHOLDS

        if not company_metrics:
            raise ValueError("Cannot compare cohort risk: company_metrics is empty.")

        company_profiles: Dict[str, CompanyRiskProfile] = {}
        all_eval_years_set = set()

        # 1. Process each company independently to maintain strict company isolation
        for company, metrics in company_metrics.items():
            comp_years = sorted(set(
                yr for m_dict in metrics.values() for yr in m_dict.keys()
            ))
            if target_years:
                eval_years = [y for y in comp_years if y in target_years]
            else:
                eval_years = comp_years

            all_eval_years_set.update(eval_years)

            # Detect atomic signals
            signals = FinancialRiskSignalDetector.detect_signals_for_company(
                company=company,
                metrics_by_year=metrics,
                thresholds=thresholds
            )

            # Analyze persistence
            persistence_recs = RiskPersistenceAnalyzer.analyze_persistence(
                company=company,
                active_signals=signals,
                available_years=eval_years,
                thresholds=thresholds
            )
            has_persistent = any(p.persistence_type.value in ["persistent", "accelerating"] for p in persistence_recs)

            # Detect composite patterns across evaluated years
            composites = []
            for yr in eval_years:
                yr_comp = CompositeRiskAnalyzer.detect_composite_patterns(
                    company=company,
                    financial_year=yr,
                    active_signals=signals,
                    metrics_by_year=metrics,
                    thresholds=thresholds
                )
                composites.extend(yr_comp)

            # Determine maximum observed severity tier
            max_tier = CompositeRiskAnalyzer.assign_severity_tier(
                active_signals=signals,
                composite_patterns=composites,
                has_persistent_signal=has_persistent
            )

            # Determine cash conversion status
            ni_dict = metrics.get("net_income", {})
            ocf_dict = metrics.get("operating_cash_flow", {})
            if any(ni_dict.get(y, 0) < 0 for y in eval_years):
                cc_status = "undefined_negative_earnings_base"
            elif any(abs(ni_dict.get(y, 1)) <= 1e-6 for y in eval_years):
                cc_status = "undefined_zero_earnings_base"
            elif ocf_dict and ni_dict:
                cc_status = "valid_positive_earnings"
            else:
                cc_status = "insufficient_data"

            # Summary statement
            tier_str = max_tier.value if max_tier else "baseline_stable"
            summary_statement = (
                f"{company}: {len(signals)} active risk signals, {len(composites)} composite patterns, "
                f"maximum observed tier: {tier_str} across {len(eval_years)} evaluated years."
            )

            company_profiles[company] = CompanyRiskProfile(
                company=company,
                evaluated_years=eval_years,
                reporting_years_coverage_count=len(eval_years),
                active_signals=signals,
                persistence_records=persistence_recs,
                composite_patterns=composites,
                max_severity_tier=max_tier,
                cash_conversion_status=cc_status,
                summary_statement=summary_statement
            )

        comparison_years = sorted(all_eval_years_set)

        # 2. Assemble Auditable Incidence Matrix & Rankings
        incidence_matrix: List[Dict[str, Any]] = []
        rankings: List[Dict[str, Any]] = []

        # Tier sorting weight (None -> Tier 1 -> Tier 2 -> Tier 3)
        tier_weight = {
            None: 0,
            RiskSeverityTier.TIER_1_MONITORED: 1,
            RiskSeverityTier.TIER_2_ELEVATED: 2,
            RiskSeverityTier.TIER_3_COMPOUND: 3
        }

        # Deterministic ordering by observed signal incidence within cohort
        sorted_companies = sorted(
            company_profiles.keys(),
            key=lambda c: (
                tier_weight.get(company_profiles[c].max_severity_tier, 0),
                len(company_profiles[c].active_signals),
                len(company_profiles[c].composite_patterns),
                -company_profiles[c].reporting_years_coverage_count  # Higher coverage with same signals ranks slightly earlier
            )
        )

        for rank_idx, comp in enumerate(sorted_companies, start=1):
            prof = company_profiles[comp]
            metrics = company_metrics[comp]
            rev_dict = metrics.get("revenue", {})
            om_dict = metrics.get("operating_margin", {})

            # Cumulative revenue growth
            cum_rev_growth: Optional[float] = None
            if len(prof.evaluated_years) >= 2:
                y_first, y_last = prof.evaluated_years[0], prof.evaluated_years[-1]
                v_f, v_l = rev_dict.get(y_first), rev_dict.get(y_last)
                if v_f and v_l and abs(v_f) > 1e-6:
                    cum_rev_growth = round(((v_l - v_f) / abs(v_f)) * 100.0, 2)

            # Cumulative margin delta bps
            cum_margin_bps: Optional[float] = None
            if len(prof.evaluated_years) >= 2:
                y_first, y_last = prof.evaluated_years[0], prof.evaluated_years[-1]
                m_f, m_l = om_dict.get(y_first), om_dict.get(y_last)
                if m_f is not None and m_l is not None:
                    cum_margin_bps = round((m_l - m_f) * 100.0, 0)

            row_data = {
                "cohort_rank": rank_idx,
                "company": comp,
                "evaluated_years": prof.evaluated_years,
                "reporting_years_coverage_count": prof.reporting_years_coverage_count,
                "active_signals_count": len(prof.active_signals),
                "persistent_signals_count": sum(1 for p in prof.persistence_records if p.persistence_type.value in ["persistent", "accelerating"]),
                "composite_signals_count": len(prof.composite_patterns),
                "maximum_observed_signal_tier": prof.max_severity_tier.value if prof.max_severity_tier else "baseline_stable",
                "cumulative_revenue_growth_pct": cum_rev_growth,
                "cumulative_margin_change_bps": cum_margin_bps,
                "cash_conversion_status": prof.cash_conversion_status
            }
            incidence_matrix.append(row_data)
            rankings.append(row_data)

        return RiskIncidenceComparison(
            cohort_name=cohort_name,
            comparison_years=comparison_years,
            company_profiles=company_profiles,
            ordering_description="ranking by observed risk-signal incidence within the evaluated cohort",
            incidence_rankings=rankings,
            cohort_incidence_matrix=incidence_matrix
        )
