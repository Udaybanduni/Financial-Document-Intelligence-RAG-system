"""
Financial Intelligence Engine & Orchestrator (Stage 7)
======================================================
Top-level orchestrator connecting:
  - Query interpretation & intent routing
  - Stage 6 FinancialMetricExtractor & EvidencePack
  - TrendDetector (trajectories, consecutive AAGR, turning points)
  - FinancialPatternDetector (guarded DOL, margin dynamics, neutral patterns)
  - MultiCompanyBenchmarker (peer cohort ranking & outperformance spread)
  - Grounded, non-causal explanation synthesis with full audit provenance

Guarantees:
  - Zero LLM arithmetic: All calculations executed deterministically in Python.
  - Zero ungrounded causal claims: Reports what occurred mathematically;
    never assumes or hallucinates external business causes.
  - Neutral framing: Purely factual descriptions without evaluative bias.
  - Strict company isolation: Evidence partitions preserved across all stages.
"""

import re
import logging
from typing import List, Dict, Optional, Tuple, Any, Union

try:
    from rag.evidence import EvidencePack, EvidenceItem
    from rag.query_processor import COMPANY_ALIASES
    from analytics.metric_types import FinancialMetricType, METRIC_DEFINITIONS
    from analytics.extractor import (
        FinancialMetricExtractor,
        ExtractedFinancialValue,
        MissingEvidenceState,
        AmbiguousExtractionState
    )
    from analytics.calculator import CalculationRecord
    from analytics.analytics_engine import FinancialAnalyticsEngine
    from intelligence.intelligence_types import (
        IntelligenceThresholds,
        DEFAULT_THRESHOLDS,
        TrendClassification,
        PatternType,
        TrendResult,
        FinancialPattern,
        OperatingLeverageRecord,
        CompanyBenchmarkResult,
        InsufficientIntelligenceState,
        FinancialIntelligenceResponse
    )
    from intelligence.trend_detector import TrendDetector
    from intelligence.pattern_detector import FinancialPatternDetector
    from intelligence.benchmarker import MultiCompanyBenchmarker
except ImportError:
    from src.rag.evidence import EvidencePack, EvidenceItem
    from src.rag.query_processor import COMPANY_ALIASES
    from src.analytics.metric_types import FinancialMetricType, METRIC_DEFINITIONS
    from src.analytics.extractor import (
        FinancialMetricExtractor,
        ExtractedFinancialValue,
        MissingEvidenceState,
        AmbiguousExtractionState
    )
    from src.analytics.calculator import CalculationRecord
    from src.analytics.analytics_engine import FinancialAnalyticsEngine
    from src.intelligence.intelligence_types import (
        IntelligenceThresholds,
        DEFAULT_THRESHOLDS,
        TrendClassification,
        PatternType,
        TrendResult,
        FinancialPattern,
        OperatingLeverageRecord,
        CompanyBenchmarkResult,
        InsufficientIntelligenceState,
        FinancialIntelligenceResponse
    )
    from src.intelligence.trend_detector import TrendDetector
    from src.intelligence.pattern_detector import FinancialPatternDetector
    from src.intelligence.benchmarker import MultiCompanyBenchmarker

logger = logging.getLogger(__name__)


class FinancialIntelligenceEngine:
    """
    Orchestrates deterministic multi-year and multi-company financial intelligence.
    """

    def __init__(self, thresholds: Optional[IntelligenceThresholds] = None):
        self.thresholds = thresholds or DEFAULT_THRESHOLDS

    @classmethod
    def interpret_query(cls, query: str) -> Dict[str, Any]:
        """
        Parses an intelligence query to determine:
          - Target companies (canonicalized)
          - Target metrics
          - Target financial years
          - Intelligence intent ('trend_analysis', 'cross_metric_pattern', 'peer_benchmarking', 'comprehensive')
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

        # Cross-metric dependency expansion
        if any(w in lower for w in ["leverage", "operating leverage"]):
            for m in ["revenue", "operating_income"]:
                if m not in detected_metrics:
                    detected_metrics.append(m)

        if "margin" in lower:
            for m in ["revenue", "operating_income"]:
                if m not in detected_metrics:
                    detected_metrics.append(m)

        if any(w in lower for w in ["cash flow", "conversion"]):
            for m in ["operating_cash_flow", "net_income"]:
                if m not in detected_metrics:
                    detected_metrics.append(m)

        if any(w in lower for w in ["r&d", "research"]):
            for m in ["research_and_development", "revenue"]:
                if m not in detected_metrics:
                    detected_metrics.append(m)

        if not detected_metrics:
            detected_metrics = ["revenue"]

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
        is_benchmarking = len(detected_companies) > 1 or any(
            w in lower for w in ["compare", "benchmark", "versus", "vs", "cohort", "peer", "outperform"]
        )
        is_cross_metric = len(detected_metrics) > 1 or any(
            w in lower for w in ["margin", "leverage", "r&d", "cash flow", "relationship", "divergence"]
        )
        is_trend = any(
            w in lower for w in ["trend", "evolve", "over the last", "trajectory", "growth", "slowdown", "history"]
        ) or len(detected_years) >= 3

        if is_benchmarking:
            intent = "peer_benchmarking"
        elif is_cross_metric:
            intent = "cross_metric_pattern"
        elif is_trend:
            intent = "trend_analysis"
        else:
            intent = "comprehensive"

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
    ) -> FinancialIntelligenceResponse:
        """
        Executes end-to-end financial intelligence on provided evidence or extracted values.
        """
        parsed = self.interpret_query(query)
        companies = parsed["companies"]
        metrics = parsed["metrics"]
        years = parsed["years"]
        intent = parsed["intent"]

        all_extracted: List[ExtractedFinancialValue] = []
        if extracted_values:
            all_extracted.extend(extracted_values)

        # 1. Extract values from EvidenceItems if provided
        citations: List[Dict[str, Any]] = []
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

            for m_str in metrics:
                try:
                    m_type = FinancialMetricType(m_str)
                except ValueError:
                    continue

                for comp in (companies or [item.company for item in evidence_items]):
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

        # 2. Check Insufficient Evidence
        if not all_extracted:
            insufficient = InsufficientIntelligenceState(
                company=companies[0] if companies else None,
                query=query,
                reason="No verifiable financial metric values found in the provided evidence.",
                available_years=[],
                missing_metrics=metrics,
                message="Unable to perform financial intelligence: evidence does not contain requested metrics."
            )
            return FinancialIntelligenceResponse(
                query=query,
                intent=intent,
                companies=companies,
                metrics=metrics,
                years=years,
                status="insufficient_evidence",
                narrative_explanation=insufficient.message,
                insufficient_evidence_state=insufficient,
                evidence_citations=citations
            )

        # Deduplicate extracted values
        unique_vals: List[ExtractedFinancialValue] = []
        seen_keys = set()
        for v in all_extracted:
            k = (v.company.lower(), v.metric_name.lower(), v.financial_year)
            if k not in seen_keys:
                seen_keys.add(k)
                unique_vals.append(v)

        # Partition values by company and metric
        values_by_comp_metric: Dict[str, Dict[str, List[ExtractedFinancialValue]]] = {}
        for v in unique_vals:
            comp_name = v.company
            m_name = v.metric_name
            if comp_name not in values_by_comp_metric:
                values_by_comp_metric[comp_name] = {}
            if m_name not in values_by_comp_metric[comp_name]:
                values_by_comp_metric[comp_name][m_name] = []
            values_by_comp_metric[comp_name][m_name].append(v)

        target_companies = companies or list(values_by_comp_metric.keys())

        # 3. Execute Trend Detection
        trend_results: Dict[str, Dict[str, TrendResult]] = {}
        all_calculations: List[CalculationRecord] = []

        for comp in target_companies:
            trend_results[comp] = {}
            comp_metrics = values_by_comp_metric.get(comp, {})
            for m_name, vals in comp_metrics.items():
                if len(vals) >= 1:
                    trend_res = TrendDetector.analyze_trend(
                        extracted_values=vals,
                        company=comp,
                        metric=m_name,
                        thresholds=self.thresholds
                    )
                    trend_results[comp][m_name] = trend_res
                    all_calculations.extend(trend_res.calculation_records)

        # 4. Execute Cross-Metric Pattern Detection
        detected_patterns: List[FinancialPattern] = []
        all_dol_records: List[OperatingLeverageRecord] = []

        for comp in target_companies:
            comp_metrics = values_by_comp_metric.get(comp, {})
            # Assemble metrics_by_year: metric -> {year: float}
            aligned_for_comp: Dict[str, Dict[int, float]] = {}
            for m_name, vals in comp_metrics.items():
                aligned_for_comp[m_name] = {v.financial_year: v.raw_value for v in vals}

            pats, dols = FinancialPatternDetector.detect_patterns(
                company=comp,
                metrics_by_year=aligned_for_comp,
                thresholds=self.thresholds,
                citations=citations
            )
            detected_patterns.extend(pats)
            all_dol_records.extend(dols)

        # 5. Execute Multi-Company Benchmarking (if >= 2 companies)
        benchmarking_result: Optional[CompanyBenchmarkResult] = None
        primary_metric = metrics[0] if metrics else "revenue"

        if len(target_companies) >= 2:
            cohort_input: Dict[str, List[ExtractedFinancialValue]] = {}
            for comp in target_companies:
                cohort_input[comp] = values_by_comp_metric.get(comp, {}).get(primary_metric, [])

            if any(cohort_input.values()):
                benchmarking_result = MultiCompanyBenchmarker.benchmark_cohort(
                    company_values=cohort_input,
                    metric=primary_metric,
                    cohort_name="Target Peers",
                    target_years=years or None,
                    thresholds=self.thresholds
                )
                all_calculations.extend(benchmarking_result.calculation_records)

        # 6. Synthesize Factual, Grounded, Non-Causal Explanation
        narrative = self._synthesize_explanation(
            query=query,
            companies=target_companies,
            metrics=metrics,
            trend_results=trend_results,
            patterns=detected_patterns,
            dols=all_dol_records,
            benchmarking=benchmarking_result
        )

        return FinancialIntelligenceResponse(
            query=query,
            intent=intent,
            companies=target_companies,
            metrics=metrics,
            years=years,
            status="success",
            trend_results=trend_results,
            detected_patterns=detected_patterns,
            operating_leverage_records=all_dol_records,
            benchmarking_result=benchmarking_result,
            aligned_matrix=benchmarking_result.matrix if benchmarking_result else None,
            calculation_records=all_calculations,
            extracted_values=unique_vals,
            narrative_explanation=narrative,
            evidence_citations=citations,
            limitations=[
                "Causal business drivers are reported strictly if explicitly disclosed in Item 7 MD&A.",
                "Non-consecutive years are excluded from consecutive-interval AAGR calculations."
            ]
        )

    def _synthesize_explanation(
        self,
        query: str,
        companies: List[str],
        metrics: List[str],
        trend_results: Dict[str, Dict[str, TrendResult]],
        patterns: List[FinancialPattern],
        dols: List[OperatingLeverageRecord],
        benchmarking: Optional[CompanyBenchmarkResult]
    ) -> str:
        """
        Assembles a purely factual, grounded narrative without subjective praise or ungrounded causation.
        """
        lines: List[str] = [f"Financial Intelligence Analysis: '{query}'\n"]

        # Trajectory summaries
        for comp, m_dict in trend_results.items():
            for m_name, tr in m_dict.items():
                lines.append(f"- {tr.summary}")
                if tr.annual_growth_rates:
                    rates_str = ", ".join(f"{yr}: {g:+.2f}%" for yr, g in sorted(tr.annual_growth_rates.items()))
                    lines.append(f"  Annual Growth Rates: {rates_str}.")

        # Patterns
        if patterns:
            lines.append("\nDetected Factual Relationships:")
            for p in patterns:
                lines.append(f"- [{p.company}] {p.factual_statement}")

        # Operating leverage
        valid_dols = [d for d in dols if d.status == "valid"]
        if valid_dols:
            lines.append("\nOperating Leverage (DOL):")
            for d in valid_dols:
                lines.append(f"- {d.explanation}")

        # Benchmarking
        if benchmarking:
            lines.append(f"\nPeer Cohort Benchmarking ({benchmarking.cohort_name} - {benchmarking.metric}):")
            for r in benchmarking.rankings:
                cagr_str = f"CAGR: {r['cagr']:+.2f}%" if r['cagr'] is not None else "CAGR: N/A"
                avg_str = f"Avg: {r['average_value']:,.2f} {r['unit']}" if r['average_value'] else ""
                lines.append(f"- Rank {r['rank']}: {r['company']} ({cagr_str}, {avg_str})")
            if benchmarking.outperformance_spreads:
                for k, v in benchmarking.outperformance_spreads.items():
                    lines.append(f"  Outperformance Spread: {v:+.2f} percentage points.")

        lines.append(
            "\nNote: In accordance with Stage 7 safety constraints, all findings represent verified "
            "mathematical relationships. Causal factors are reported strictly when explicitly documented "
            "in cited SEC Item 7 MD&A disclosures."
        )

        return "\n".join(lines)
