"""
Risk Intelligence Engine & Orchestrator (Stage 8)
=================================================
Top-level orchestrator connecting:
  - Query interpretation & risk intent routing
  - Stage 6 FinancialMetricExtractor & Stage 5 EvidencePack
  - Stage 7 TrendDetector & PatternDetector integration
  - FinancialRiskSignalDetector (atomic signals & guarded CCR)
  - RiskPersistenceAnalyzer (emerging, persistent, accelerating)
  - CompositeRiskAnalyzer (multi-metric interactions, neutral tiers)
  - CrossCompanyRiskBenchmarker (RiskIncidenceComparison)
  - Non-causal grounded explanation synthesis with full audit provenance

Guarantees:
  - Zero LLM arithmetic: All risk signals and tiers computed deterministically in Python.
  - Non-causal grounding: Factual financial descriptions; never generates speculative causal
    attributions unless verbatim cited in Item 7 MD&A evidence.
  - Neutral signal-aggregation categories: Explains combinations as observed signals without
    evaluative distress/default predictions.
  - Complete company isolation and audit traceability.
"""

import re
import logging
from typing import List, Dict, Optional, Tuple, Any, Union

try:
    from rag.evidence import EvidencePack, EvidenceItem
    from rag.query_processor import COMPANY_ALIASES
    from analytics.metric_types import FinancialMetricType, METRIC_DEFINITIONS
    from analytics.extractor import FinancialMetricExtractor, ExtractedFinancialValue
    from risk_intelligence.risk_types import (
        RiskIntelligenceThresholds,
        DEFAULT_RISK_THRESHOLDS,
        RiskSignalType,
        RiskPersistenceType,
        CompositeRiskType,
        RiskSeverityTier,
        AtomicRiskSignal,
        RiskPersistenceRecord,
        CompositeRiskPattern,
        CompanyRiskProfile,
        RiskIncidenceComparison,
        FinancialRiskIntelligenceResponse
    )
    from risk_intelligence.signal_detector import FinancialRiskSignalDetector
    from risk_intelligence.persistence_analyzer import RiskPersistenceAnalyzer
    from risk_intelligence.composite_analyzer import CompositeRiskAnalyzer
    from risk_intelligence.cross_company_risk import CrossCompanyRiskBenchmarker
except ImportError:
    from src.rag.evidence import EvidencePack, EvidenceItem
    from src.rag.query_processor import COMPANY_ALIASES
    from src.analytics.metric_types import FinancialMetricType, METRIC_DEFINITIONS
    from src.analytics.extractor import FinancialMetricExtractor, ExtractedFinancialValue
    from src.risk_intelligence.risk_types import (
        RiskIntelligenceThresholds,
        DEFAULT_RISK_THRESHOLDS,
        RiskSignalType,
        RiskPersistenceType,
        CompositeRiskType,
        RiskSeverityTier,
        AtomicRiskSignal,
        RiskPersistenceRecord,
        CompositeRiskPattern,
        CompanyRiskProfile,
        RiskIncidenceComparison,
        FinancialRiskIntelligenceResponse
    )
    from src.risk_intelligence.signal_detector import FinancialRiskSignalDetector
    from src.risk_intelligence.persistence_analyzer import RiskPersistenceAnalyzer
    from src.risk_intelligence.composite_analyzer import CompositeRiskAnalyzer
    from src.risk_intelligence.cross_company_risk import CrossCompanyRiskBenchmarker

logger = logging.getLogger(__name__)


class RiskIntelligenceEngine:
    """
    Orchestrates deterministic multi-year risk signal detection, persistence tracking, and cohort comparison.
    """

    def __init__(self, thresholds: Optional[RiskIntelligenceThresholds] = None):
        self.thresholds = thresholds or DEFAULT_RISK_THRESHOLDS

    @classmethod
    def interpret_query(cls, query: str) -> Dict[str, Any]:
        """
        Parses a risk intelligence query to extract:
          - Target companies
          - Target metrics
          - Evaluated financial years
          - Risk intent ('risk_signal_detection', 'risk_persistence', 'composite_risk', 'peer_risk_comparison')
        """
        lower = query.lower()

        # 1. Detect Companies
        detected_companies: List[str] = []
        for canonical, aliases in COMPANY_ALIASES.items():
            for alias in aliases:
                if re.search(r"\b" + re.escape(alias.lower()) + r"\b", lower):
                    if canonical not in detected_companies:
                        detected_companies.append(canonical)
                    break

        # 2. Detect Metrics
        detected_metrics: List[str] = []
        for m_type, m_def in METRIC_DEFINITIONS.items():
            for alias in m_def.aliases:
                if re.search(r"\b" + re.escape(alias.lower()) + r"\b", lower):
                    if m_type.value not in detected_metrics:
                        detected_metrics.append(m_type.value)
                    break

        # Always ensure core financial statements are available for comprehensive risk detection
        core_risk_metrics = ["revenue", "operating_income", "operating_margin", "net_income", "operating_cash_flow"]
        for cm in core_risk_metrics:
            if cm not in detected_metrics:
                detected_metrics.append(cm)

        # 3. Detect Years
        detected_years: List[int] = []
        year_span = re.search(r"\b(20[12]\d)\s*(?:-|to|through|–)\s*(20[12]\d)\b", lower)
        if year_span:
            start_yr = int(year_span.group(1))
            end_yr = int(year_span.group(2))
            if start_yr <= end_yr:
                detected_years = list(range(start_yr, end_yr + 1))
            else:
                detected_years = list(range(end_yr, start_yr + 1))
        else:
            single_years = re.findall(r"\b(20[12]\d)\b", lower)
            if single_years:
                detected_years = sorted(list(set(int(y) for y in single_years)))

        # 4. Intent Routing
        is_peer = len(detected_companies) > 1 or any(
            w in lower for w in ["compare", "cohort", "peer", "benchmarking", "versus", "vs"]
        )
        is_persistence = any(
            w in lower for w in ["persist", "persistence", "accelerat", "moderat", "over time", "history", "trend"]
        ) or len(detected_years) >= 3
        is_composite = any(
            w in lower for w in ["compound", "composite", "interaction", "squeeze", "disconnect", "triple"]
        )

        if is_peer:
            intent = "peer_risk_comparison"
        elif is_composite:
            intent = "composite_risk"
        elif is_persistence:
            intent = "risk_persistence"
        else:
            intent = "risk_signal_detection"

        return {
            "companies": detected_companies,
            "metrics": detected_metrics,
            "years": detected_years,
            "intent": intent
        }

    def analyze(
        self,
        query: str,
        evidence_items: Optional[List[EvidenceItem]] = None,
        extracted_values: Optional[List[ExtractedFinancialValue]] = None
    ) -> FinancialRiskIntelligenceResponse:
        """
        Executes end-to-end Risk & Trend Intelligence on evidence items or pre-extracted values.
        """
        parsed = self.interpret_query(query)
        companies = parsed["companies"]
        metrics = parsed["metrics"]
        years = parsed["years"]
        intent = parsed["intent"]

        all_extracted: List[ExtractedFinancialValue] = []
        if extracted_values:
            all_extracted.extend(extracted_values)

        citations: List[Dict[str, Any]] = []
        mda_texts: List[str] = []

        if evidence_items:
            for item in evidence_items:
                citations.append({
                    "chunk_id": item.chunk_id,
                    "company": item.company,
                    "document_year": item.document_year,
                    "financial_year": item.financial_year,
                    "section": item.section,
                    "pages": item.pages,
                    "source_file": item.source_file
                })
                # Check for Item 7 MD&A text for causal grounding
                if "item 7" in item.section.lower() or "md&a" in item.section.lower():
                    mda_texts.append(item.text)

            # Extract metrics from evidence chunks
            for m_str in metrics:
                try:
                    m_type = FinancialMetricType(m_str)
                except ValueError:
                    continue

                for comp in (companies or list(set(it.company for it in evidence_items))):
                    comp_clean = comp.strip().lower()
                    comp_items = [it for it in evidence_items if it.company.strip().lower() == comp_clean]
                    if not comp_items:
                        continue
                    resp = FinancialMetricExtractor.extract_from_evidence_items(
                        items=comp_items,
                        metric=m_type
                    )
                    if resp.status == "success" and resp.values:
                        all_extracted.extend(resp.values)

        # Check Insufficient Evidence
        if not all_extracted:
            return FinancialRiskIntelligenceResponse(
                query=query,
                intent=intent,
                companies=companies,
                evaluated_years=years,
                status="insufficient_evidence",
                company_profiles={},
                risk_incidence_comparison=None,
                narrative_explanation="Unable to perform risk intelligence: no verifiable financial metric values found in the provided evidence.",
                evidence_citations=citations,
                insufficient_evidence_state={
                    "company": companies[0] if companies else None,
                    "reason": "No verifiable financial values found in evidence."
                }
            )

        # Deduplicate extracted values
        unique_vals: List[ExtractedFinancialValue] = []
        seen_keys = set()
        for v in all_extracted:
            k = (v.company.lower(), v.metric_name.lower(), v.financial_year)
            if k not in seen_keys:
                seen_keys.add(k)
                unique_vals.append(v)

        # Assemble company metrics: company -> metric -> {year: float}
        company_metrics: Dict[str, Dict[str, Dict[int, float]]] = {}
        provenance_by_year_metric: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]] = {}

        for v in unique_vals:
            comp = v.company
            m_name = v.metric_name
            yr = v.financial_year
            if comp not in company_metrics:
                company_metrics[comp] = {}
                provenance_by_year_metric[comp] = {}
            if m_name not in company_metrics[comp]:
                company_metrics[comp][m_name] = {}
            company_metrics[comp][m_name][yr] = v.raw_value
            provenance_by_year_metric[comp][(m_name, yr)] = v.to_dict()

        target_companies = companies or list(company_metrics.keys())

        # Construct CompanyRiskProfile for each target company
        company_profiles: Dict[str, CompanyRiskProfile] = {}
        for comp in target_companies:
            metrics_dict = company_metrics.get(comp, {})
            comp_years = sorted(set(
                y for m_d in metrics_dict.values() for y in m_d.keys()
            ))
            eval_years = [y for y in comp_years if y in years] if years else comp_years

            # Atomic signals
            signals = FinancialRiskSignalDetector.detect_signals_for_company(
                company=comp,
                metrics_by_year=metrics_dict,
                provenance_by_year_metric=provenance_by_year_metric.get(comp, {}),
                thresholds=self.thresholds
            )

            # Persistence
            persistence_recs = RiskPersistenceAnalyzer.analyze_persistence(
                company=comp,
                active_signals=signals,
                available_years=eval_years,
                thresholds=self.thresholds
            )
            has_persistent = any(p.persistence_type.value in ["persistent", "accelerating"] for p in persistence_recs)

            # Composite patterns
            composites: List[CompositeRiskPattern] = []
            for yr in eval_years:
                composites.extend(
                    CompositeRiskAnalyzer.detect_composite_patterns(
                        company=comp,
                        financial_year=yr,
                        active_signals=signals,
                        metrics_by_year=metrics_dict,
                        thresholds=self.thresholds
                    )
                )

            # Max severity tier
            max_tier = CompositeRiskAnalyzer.assign_severity_tier(
                active_signals=signals,
                composite_patterns=composites,
                has_persistent_signal=has_persistent
            )

            # Cash conversion status
            ni_d = metrics_dict.get("net_income", {})
            ocf_d = metrics_dict.get("operating_cash_flow", {})
            if any(ni_d.get(y, 0) < 0 for y in eval_years):
                cc_status = "undefined_negative_earnings_base"
            elif any(abs(ni_d.get(y, 1)) <= 1e-6 for y in eval_years):
                cc_status = "undefined_zero_earnings_base"
            elif ocf_d and ni_d:
                cc_status = "valid_positive_earnings"
            else:
                cc_status = "insufficient_data"

            tier_str = max_tier.value if max_tier else "baseline_stable"
            summary_stmt = (
                f"{comp}: {len(signals)} active risk signals, {len(composites)} composite patterns, "
                f"maximum observed tier: {tier_str} across {len(eval_years)} evaluated years."
            )

            company_profiles[comp] = CompanyRiskProfile(
                company=comp,
                evaluated_years=eval_years,
                reporting_years_coverage_count=len(eval_years),
                active_signals=signals,
                persistence_records=persistence_recs,
                composite_patterns=composites,
                max_severity_tier=max_tier,
                cash_conversion_status=cc_status,
                summary_statement=summary_stmt
            )

        # Cross-company comparison if >= 2 companies
        risk_comparison: Optional[RiskIncidenceComparison] = None
        if len(target_companies) >= 2:
            risk_comparison = CrossCompanyRiskBenchmarker.compare_cohort_risk(
                company_metrics={c: company_metrics[c] for c in target_companies if c in company_metrics},
                cohort_name="Target Peers",
                target_years=years or None,
                thresholds=self.thresholds
            )

        # Synthesize non-causal explanation
        narrative = self._synthesize_risk_narrative(
            query=query,
            profiles=company_profiles,
            comparison=risk_comparison,
            mda_texts=mda_texts
        )

        return FinancialRiskIntelligenceResponse(
            query=query,
            intent=intent,
            companies=target_companies,
            evaluated_years=years or sorted(list(set(y for p in company_profiles.values() for y in p.evaluated_years))),
            status="success",
            company_profiles=company_profiles,
            risk_incidence_comparison=risk_comparison,
            narrative_explanation=narrative,
            evidence_citations=citations,
            limitations=[
                "Severity tiers are deterministic signal-aggregation categories; not default probabilities.",
                "Non-consecutive years are excluded from consecutive-interval persistence calculations.",
                "Causal business drivers are reported strictly if explicitly documented in cited SEC Item 7 MD&A."
            ]
        )

    def _synthesize_risk_narrative(
        self,
        query: str,
        profiles: Dict[str, CompanyRiskProfile],
        comparison: Optional[RiskIncidenceComparison],
        mda_texts: List[str]
    ) -> str:
        """
        Assembles a purely factual, grounded narrative without subjective risk ratings or ungrounded causation.
        """
        lines: List[str] = [f"Risk & Trend Intelligence Analysis: '{query}'\n"]

        # 1. Company profiles and active signals
        for comp, prof in profiles.items():
            tier_str = prof.max_severity_tier.value if prof.max_severity_tier else "baseline_stable"
            lines.append(f"Company: {comp} (Evaluated Years: {prof.evaluated_years}, Coverage: {prof.reporting_years_coverage_count} years)")
            lines.append(f"- Maximum Observed Signal Tier: {tier_str}")

            if prof.active_signals:
                lines.append("  Active Financial Signals:")
                for s in prof.active_signals:
                    lines.append(f"  * {s.factual_statement}")

            if prof.persistence_records:
                lines.append("  Signal Persistence & Dynamics:")
                for p in prof.persistence_records:
                    lines.append(f"  * {p.factual_summary}")

            if prof.composite_patterns:
                lines.append("  Composite Financial Patterns:")
                for cp in prof.composite_patterns:
                    lines.append(f"  * [{cp.severity_tier.value}] {cp.factual_description}")

            lines.append("")

        # 2. Cross-company incidence comparison
        if comparison:
            lines.append(f"Cross-Company Risk Incidence Comparison ({comparison.cohort_name}):")
            lines.append(f"Ordering: {comparison.ordering_description}\n")
            for r in comparison.incidence_rankings:
                tier_label = r['maximum_observed_signal_tier']
                lines.append(
                    f"- Rank {r['cohort_rank']}: {r['company']} (Observed Tier: {tier_label}, "
                    f"Active Signals: {r['active_signals_count']}, Persistent: {r['persistent_signals_count']}, "
                    f"Coverage: {r['reporting_years_coverage_count']} yrs)"
                )
            lines.append("")

        # 3. Non-causal safety notice
        lines.append(
            "Note: In accordance with Stage 8 safety rules, all risk findings represent verified mathematical "
            "signal aggregations. Tier categories describe observed combinations of signals rather than default "
            "probabilities. External causal drivers are reported strictly when explicitly documented in cited SEC Item 7 MD&A disclosures."
        )

        return "\n".join(lines)
