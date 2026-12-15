"""
Financial Analytics Engine & End-to-End Orchestrator (Stage 6)
==============================================================
Deterministic, evidence-grounded financial analytics engine.
Orchestrates:
  - Query interpretation (companies, canonical metrics, financial years, intent)
  - Phase 3 FinancialMetricExtractor for table & line-item disclosures
  - Phase 1 FinancialNumberNormalizer for unit resolution & magnitude alignment
  - Phase 2 DeterministicAnalyticsCalculator for verified mathematical arithmetic
  - Phase 4 MultiCompanyComparator for isolated multi-entity benchmarking
  - Complete citation and provenance tracking

Guarantees:
  - Zero LLM arithmetic.
  - Zero cross-company contamination.
  - Never silently guesses units or interpolates missing financial numbers.
  - Returns structured MissingEvidenceState and AmbiguousExtractionState.
"""

import re
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any, Union, Tuple

from rag.evidence import EvidencePack, EvidenceItem
from rag.query_processor import COMPANY_ALIASES
from analytics.metric_types import FinancialMetricType, METRIC_DEFINITIONS
from analytics.normalizer import FinancialNumberNormalizer, NormalizedNumber
from analytics.calculator import DeterministicAnalyticsCalculator, CalculationRecord
from analytics.extractor import (
    FinancialMetricExtractor,
    ExtractedFinancialValue,
    MissingEvidenceState,
    AmbiguousExtractionState,
    MetricExtractionResponse
)
from analytics.multi_company import (
    MultiCompanyComparator,
    MultiCompanyComparisonResult,
    canonicalize_company_name
)

logger = logging.getLogger(__name__)


@dataclass
class FinancialAnalyticsResponse:
    """Standardized response schema for financial analytics queries."""
    query: str
    intent: str  # "yoy_growth", "multi_year_trend", "margin_analysis", "cagr", "multi_company_comparison", "missing_evidence", "ambiguous_evidence", "unsupported"
    companies: List[str]
    metric: str
    target_years: List[int]
    status: str  # "success", "missing", "ambiguous", "error"
    extracted_values: List[ExtractedFinancialValue] = field(default_factory=list)
    calculation_records: List[CalculationRecord] = field(default_factory=list)
    comparison_table: Optional[List[Dict[str, Any]]] = None
    narrative_summary: str = ""
    missing_evidence_state: Optional[MissingEvidenceState] = None
    ambiguous_extraction_state: Optional[AmbiguousExtractionState] = None
    citations: List[Dict[str, Any]] = field(default_factory=list)
    audit_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "intent": self.intent,
            "companies": self.companies,
            "metric": self.metric,
            "target_years": self.target_years,
            "status": self.status,
            "extracted_values": [v.to_dict() for v in self.extracted_values],
            "calculation_records": [c.to_dict() for c in self.calculation_records],
            "comparison_table": self.comparison_table,
            "narrative_summary": self.narrative_summary,
            "missing_evidence_state": self.missing_evidence_state.to_dict() if self.missing_evidence_state else None,
            "ambiguous_extraction_state": self.ambiguous_extraction_state.to_dict() if self.ambiguous_extraction_state else None,
            "citations": self.citations,
            "audit_notes": self.audit_notes
        }


class FinancialAnalyticsEngine:
    """
    Deterministic orchestrator for financial analytics.
    """

    YEAR_SPAN_REGEX = re.compile(r"\b(20[12]\d)\s*(?:-|to|through|–)\s*(20[12]\d)\b", re.IGNORECASE)
    SINGLE_YEAR_REGEX = re.compile(r"(?:fy|fiscal\s*year)?\s*(20[12]\d)\b", re.IGNORECASE)

    def __init__(self, retriever: Optional[Any] = None):
        self.retriever = retriever

    @classmethod
    def interpret_query(cls, query: str) -> Dict[str, Any]:
        """
        Parses an analytics query to determine:
          - Target companies (canonicalized)
          - Target metric
          - Target financial years
          - Calculation/Analytics intent
        """
        lower = query.lower()

        # 1. Detect Companies
        detected_companies: List[str] = []
        for canonical, aliases in COMPANY_ALIASES.items():
            for alias in aliases:
                # Match word boundary
                if re.search(r"\b" + re.escape(alias) + r"\b", lower):
                    if canonical not in detected_companies:
                        detected_companies.append(canonical)
                    break

        # 2. Detect Years
        years: List[int] = []
        span_match = cls.YEAR_SPAN_REGEX.search(query)
        if span_match:
            y1 = int(span_match.group(1))
            y2 = int(span_match.group(2))
            start_y, end_y = min(y1, y2), max(y1, y2)
            years = list(range(start_y, end_y + 1))
        else:
            all_years = [int(m.group(1)) for m in cls.SINGLE_YEAR_REGEX.finditer(query)]
            # Preserve order, deduplicate
            for y in all_years:
                if y not in years:
                    years.append(y)
            years.sort()

        # 3. Detect Metric
        metric = FinancialMetricType.REVENUE  # default fallback
        if "operating margin" in lower or "operating profit margin" in lower:
            metric = FinancialMetricType.OPERATING_MARGIN
        elif "gross margin" in lower or "gross profit margin" in lower:
            metric = FinancialMetricType.GROSS_MARGIN
        elif "net margin" in lower or "net profit margin" in lower or "profit margin" in lower:
            metric = FinancialMetricType.NET_MARGIN
        elif "operating income" in lower or "operating profit" in lower or "income from operations" in lower:
            metric = FinancialMetricType.OPERATING_INCOME
        elif "net income" in lower or "net earnings" in lower:
            metric = FinancialMetricType.NET_INCOME
        elif "diluted eps" in lower or "eps" in lower or "earnings per share" in lower:
            metric = FinancialMetricType.DILUTED_EPS
        elif "operating cash flow" in lower or "cash flow" in lower:
            metric = FinancialMetricType.OPERATING_CASH_FLOW
        elif "r&d" in lower or "research and development" in lower:
            metric = FinancialMetricType.RESEARCH_AND_DEVELOPMENT
        elif "aws" in lower or "segment revenue" in lower or "cloud revenue" in lower:
            metric = FinancialMetricType.SEGMENT_REVENUE
        elif "gross profit" in lower:
            metric = FinancialMetricType.GROSS_PROFIT
        elif "revenue" in lower or "sales" in lower:
            metric = FinancialMetricType.REVENUE

        # 4. Detect Intent
        if len(detected_companies) >= 2:
            intent = "multi_company_comparison"
        elif "cagr" in lower or "compound annual growth" in lower:
            intent = "cagr"
        elif "margin" in lower or metric in [FinancialMetricType.OPERATING_MARGIN, FinancialMetricType.GROSS_MARGIN, FinancialMetricType.NET_MARGIN]:
            intent = "margin_analysis"
        elif len(years) >= 3 or "trend" in lower or "over time" in lower:
            intent = "multi_year_trend"
        elif len(years) == 2 or any(k in lower for k in ["yoy", "change", "growth", "grow", "increased", "decreased"]):
            intent = "yoy_growth"
        else:
            intent = "single_metric"

        return {
            "companies": detected_companies,
            "metric": metric,
            "years": years,
            "intent": intent
        }

    def analyze(
        self,
        query: str,
        evidence_pack: Optional[EvidencePack] = None,
        evidence_items: Optional[List[EvidenceItem]] = None
    ) -> FinancialAnalyticsResponse:
        """
        Executes end-to-end financial analytics for a query.
        """
        # 1. Interpret Query
        parsed = self.interpret_query(query)
        companies = parsed["companies"]
        metric = parsed["metric"]
        years = parsed["years"]
        intent = parsed["intent"]

        # 2. Collect Evidence
        items: List[EvidenceItem] = []
        if evidence_pack:
            items.extend(evidence_pack.evidence)
        elif evidence_items:
            items.extend(evidence_items)
        elif self.retriever:
            # Live retrieval via Stage 5 retriever if provided
            try:
                ep = self.retriever.retrieve_evidence_pack(query)
                items.extend(ep.evidence)
            except Exception as e:
                logger.warning(f"Live retrieval failed: {e}")

        # Guard: Check for unsupported or completely missing entities
        if not companies and not items:
            return FinancialAnalyticsResponse(
                query=query,
                intent="unsupported",
                companies=[],
                metric=metric.value if isinstance(metric, FinancialMetricType) else str(metric),
                target_years=years,
                status="error",
                narrative_summary="Could not identify target company or retrieve financial evidence for the query."
            )

        # Default company from evidence if single company in evidence
        if not companies and items:
            ev_companies = list({item.company for item in items if item.company})
            if len(ev_companies) == 1:
                companies = ev_companies

        # 3. Route to Intent Handler
        if intent == "multi_company_comparison" and len(companies) >= 2:
            return self._handle_multi_company_comparison(query, companies, metric, years, items)
        elif intent == "yoy_growth":
            return self._handle_yoy_growth(query, companies[0] if companies else None, metric, years, items)
        elif intent == "multi_year_trend":
            return self._handle_multi_year_trend(query, companies[0] if companies else None, metric, years, items)
        elif intent == "cagr":
            return self._handle_cagr(query, companies[0] if companies else None, metric, years, items)
        elif intent == "margin_analysis":
            return self._handle_margin_analysis(query, companies[0] if companies else None, metric, years, items)
        else:
            # Single metric point-in-time extraction
            return self._handle_single_metric(query, companies[0] if companies else None, metric, years, items)

    def _handle_multi_company_comparison(
        self,
        query: str,
        companies: List[str],
        metric: FinancialMetricType,
        years: List[int],
        items: List[EvidenceItem]
    ) -> FinancialAnalyticsResponse:
        """Handles cross-company comparison via Phase 4 MultiCompanyComparator."""
        try:
            result = MultiCompanyComparator.compare(
                companies=companies,
                metric=metric,
                unified_evidence=items,
                years=years or None
            )

            # Build narrative summary
            table = result.comparison_table
            summary_parts = []
            if table:
                latest_row = table[-1]
                yr = latest_row.get("financial_year")
                co1, co2 = result.companies[0], result.companies[1]
                v1, v2 = latest_row.get(co1), latest_row.get(co2)
                diff = latest_row.get("difference")
                ratio = latest_row.get("ratio")
                if v1 is not None and v2 is not None:
                    summary_parts.append(
                        f"In FY{yr}, {co1} reported {metric.value} of {v1:,.2f} {result.common_unit} "
                        f"versus {co2} at {v2:,.2f} {result.common_unit} "
                        f"(difference: {diff:+,.2f} {result.common_unit}, ratio: {ratio:.2f}x)."
                    )

            narrative = " ".join(summary_parts) if summary_parts else "Multi-company comparison completed."

            extracted_vals: List[ExtractedFinancialValue] = []
            for s in result.company_series.values():
                extracted_vals.extend(s.values_by_year.values())

            return FinancialAnalyticsResponse(
                query=query,
                intent="multi_company_comparison",
                companies=result.companies,
                metric=result.metric,
                target_years=result.target_years,
                status="success",
                extracted_values=extracted_vals,
                calculation_records=result.calculation_records,
                comparison_table=result.comparison_table,
                narrative_summary=narrative,
                missing_evidence_state=result.missing_evidence.get(companies[0]) if result.missing_evidence else None,
                citations=result.provenance,
                audit_notes=result.summary_notes
            )
        except Exception as e:
            return FinancialAnalyticsResponse(
                query=query,
                intent="multi_company_comparison",
                companies=companies,
                metric=metric.value,
                target_years=years,
                status="error",
                narrative_summary=f"Multi-company comparison failed: {e}",
                audit_notes=[str(e)]
            )

    def _handle_yoy_growth(
        self,
        query: str,
        company: Optional[str],
        metric: FinancialMetricType,
        years: List[int],
        items: List[EvidenceItem]
    ) -> FinancialAnalyticsResponse:
        """Handles YoY percentage growth and absolute change."""
        resp = FinancialMetricExtractor.extract_from_evidence_items(
            items=items,
            metric=metric,
            company=company
        )

        if resp.status == "missing" or not resp.values:
            return FinancialAnalyticsResponse(
                query=query,
                intent="yoy_growth",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=years,
                status="missing",
                missing_evidence_state=resp.missing_state,
                narrative_summary=f"Evidence for {company} {metric.value} is missing or insufficient."
            )

        if resp.status == "ambiguous":
            return FinancialAnalyticsResponse(
                query=query,
                intent="yoy_growth",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=years,
                status="ambiguous",
                ambiguous_extraction_state=resp.ambiguous_state,
                narrative_summary=f"Extraction is ambiguous: {resp.ambiguous_state.reason}"
            )

        # Map extracted values by financial_year
        val_map = {v.financial_year: v for v in resp.values}
        avail_years = sorted(val_map.keys())

        # Determine y_prior and y_curr
        if len(years) >= 2:
            y_prior, y_curr = years[0], years[1]
        elif len(avail_years) >= 2:
            y_prior, y_curr = avail_years[-2], avail_years[-1]
        else:
            return FinancialAnalyticsResponse(
                query=query,
                intent="yoy_growth",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=years,
                status="missing",
                missing_evidence_state=MissingEvidenceState(
                    company=company,
                    metric_name=metric.value,
                    requested_year=years[0] if years else None,
                    reason="Requires two consecutive financial years to compute YoY growth."
                ),
                narrative_summary=f"Insufficient multi-year disclosures for {company} to compute YoY growth."
            )

        if y_prior not in val_map or y_curr not in val_map:
            missing_yr = y_prior if y_prior not in val_map else y_curr
            return FinancialAnalyticsResponse(
                query=query,
                intent="yoy_growth",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=[y_prior, y_curr],
                status="missing",
                missing_evidence_state=MissingEvidenceState(
                    company=company,
                    metric_name=metric.value,
                    requested_year=missing_yr,
                    reason=f"Financial year {missing_yr} not found in retrieved evidence for {company}."
                ),
                narrative_summary=f"Financial disclosures for {company} in FY{missing_yr} were not found in evidence."
            )

        v_prior = val_map[y_prior]
        v_curr = val_map[y_curr]

        # Check unit validity
        if not v_prior.is_unit_resolved or not v_curr.is_unit_resolved:
            return FinancialAnalyticsResponse(
                query=query,
                intent="yoy_growth",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=[y_prior, y_curr],
                status="error",
                narrative_summary=f"Cannot compute YoY growth: unresolved unit detected (FY{y_prior}: '{v_prior.unit}', FY{y_curr}: '{v_curr.unit}')."
            )

        # Execute deterministic arithmetic
        try:
            # Align magnitudes
            num_prior = FinancialNumberNormalizer.normalize_token(v_prior.raw_token, context=v_prior.raw_line, default_unit=v_prior.unit)
            num_curr = FinancialNumberNormalizer.normalize_token(v_curr.raw_token, context=v_curr.raw_line, default_unit=v_curr.unit)

            calcs: List[CalculationRecord] = []
            yoy_rec = DeterministicAnalyticsCalculator.calculate_yoy_growth_from_normalized(
                norm_prior=num_prior,
                norm_current=num_curr,
                year_prior=y_prior,
                year_current=y_curr,
                provenance={"company": company, "metric": metric.value}
            )
            calcs.append(yoy_rec)

            diff_rec = DeterministicAnalyticsCalculator.calculate_absolute_change_from_normalized(
                norm_prior=num_prior,
                norm_current=num_curr,
                year_prior=y_prior,
                year_current=y_curr,
                provenance={"company": company, "metric": metric.value}
            )
            calcs.append(diff_rec)

            narrative = (
                f"{company}'s {metric.value} changed by {yoy_rec.result_value:+.2f}% "
                f"({diff_rec.result_value:+,.2f} {diff_rec.result_unit}) from FY{y_prior} to FY{y_curr} "
                f"({num_prior.raw_value:,.2f} {v_prior.unit} to {num_curr.raw_value:,.2f} {v_curr.unit})."
            )

            citations = [v_prior.to_dict(), v_curr.to_dict()]

            return FinancialAnalyticsResponse(
                query=query,
                intent="yoy_growth",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=[y_prior, y_curr],
                status="success",
                extracted_values=[v_prior, v_curr],
                calculation_records=calcs,
                narrative_summary=narrative,
                citations=citations
            )
        except ZeroDivisionError as zde:
            return FinancialAnalyticsResponse(
                query=query,
                intent="yoy_growth",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=[y_prior, y_curr],
                status="error",
                narrative_summary=f"YoY calculation refused: base value in FY{y_prior} is zero.",
                audit_notes=[str(zde)]
            )
        except Exception as e:
            return FinancialAnalyticsResponse(
                query=query,
                intent="yoy_growth",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=[y_prior, y_curr],
                status="error",
                narrative_summary=f"Calculation error: {e}",
                audit_notes=[str(e)]
            )

    def _handle_multi_year_trend(
        self,
        query: str,
        company: Optional[str],
        metric: FinancialMetricType,
        years: List[int],
        items: List[EvidenceItem]
    ) -> FinancialAnalyticsResponse:
        """Handles multi-year time series trends and consecutive YoY changes."""
        resp = FinancialMetricExtractor.extract_from_evidence_items(
            items=items,
            metric=metric,
            company=company
        )

        if resp.status == "missing" or not resp.values:
            return FinancialAnalyticsResponse(
                query=query,
                intent="multi_year_trend",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=years,
                status="missing",
                missing_evidence_state=resp.missing_state,
                narrative_summary=f"No multi-year evidence found for {company} {metric.value}."
            )

        val_map = {v.financial_year: v for v in resp.values}
        target_yrs = sorted([y for y in years if y in val_map]) if years else sorted(val_map.keys())

        if len(target_yrs) < 2:
            return FinancialAnalyticsResponse(
                query=query,
                intent="multi_year_trend",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=target_yrs,
                status="missing",
                missing_evidence_state=MissingEvidenceState(
                    company=company,
                    metric_name=metric.value,
                    requested_year=years[0] if years else None,
                    reason="Multi-year trend requires at least 2 distinct years."
                ),
                narrative_summary=f"Fewer than 2 financial years available for {company} {metric.value}."
            )

        calcs: List[CalculationRecord] = []
        citations: List[Dict[str, Any]] = []
        trend_rows: List[Dict[str, Any]] = []

        for i in range(len(target_yrs) - 1):
            yp = target_yrs[i]
            yc = target_yrs[i + 1]
            vp = val_map[yp]
            vc = val_map[yc]
            citations.extend([vp.to_dict(), vc.to_dict()])

            # YoY and diff
            try:
                yoy = DeterministicAnalyticsCalculator.calculate_yoy_growth(
                    val_prior=vp.raw_value,
                    val_current=vc.raw_value,
                    year_prior=yp,
                    year_current=yc,
                    unit_label=vc.unit
                )
                calcs.append(yoy)
                diff = DeterministicAnalyticsCalculator.calculate_absolute_change(
                    val_prior=vp.raw_value,
                    val_current=vc.raw_value,
                    year_prior=yp,
                    year_current=yc,
                    unit_label=vc.unit
                )
                calcs.append(diff)
                trend_rows.append({
                    "period": f"{yp}-{yc}",
                    "start_value": vp.raw_value,
                    "end_value": vc.raw_value,
                    "yoy_growth": f"{yoy.result_value:+.2f}%",
                    "absolute_change": diff.result_value,
                    "unit": vc.unit
                })
            except Exception as e:
                logger.warning(f"Trend calculation error for {yp}-{yc}: {e}")

        # Multi-year CAGR over entire span
        y_start, y_end = target_yrs[0], target_yrs[-1]
        v_start, v_end = val_map[y_start].raw_value, val_map[y_end].raw_value
        if y_end - y_start >= 2 and v_start > 0 and v_end > 0:
            cagr = DeterministicAnalyticsCalculator.calculate_cagr(v_start, v_end, y_start, y_end)
            calcs.append(cagr)

        narrative = f"{company} {metric.value} multi-year trend spanning {target_yrs[0]} to {target_yrs[-1]}."

        return FinancialAnalyticsResponse(
            query=query,
            intent="multi_year_trend",
            companies=[company] if company else [],
            metric=metric.value,
            target_years=target_yrs,
            status="success",
            extracted_values=[val_map[y] for y in target_yrs],
            calculation_records=calcs,
            comparison_table=trend_rows,
            narrative_summary=narrative,
            citations=citations
        )

    def _handle_cagr(
        self,
        query: str,
        company: Optional[str],
        metric: FinancialMetricType,
        years: List[int],
        items: List[EvidenceItem]
    ) -> FinancialAnalyticsResponse:
        """Handles Compound Annual Growth Rate calculations with non-positive guards."""
        resp = FinancialMetricExtractor.extract_from_evidence_items(
            items=items,
            metric=metric,
            company=company
        )

        if resp.status == "missing" or not resp.values:
            return FinancialAnalyticsResponse(
                query=query,
                intent="cagr",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=years,
                status="missing",
                missing_evidence_state=resp.missing_state,
                narrative_summary=f"Evidence for {company} {metric.value} CAGR is missing."
            )

        val_map = {v.financial_year: v for v in resp.values}
        avail_years = sorted(val_map.keys())

        if len(years) >= 2:
            y_start, y_end = years[0], years[-1]
        elif len(avail_years) >= 2:
            y_start, y_end = avail_years[0], avail_years[-1]
        else:
            return FinancialAnalyticsResponse(
                query=query,
                intent="cagr",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=years,
                status="missing",
                missing_evidence_state=MissingEvidenceState(
                    company=company,
                    metric_name=metric.value,
                    requested_year=years[0] if years else None,
                    reason="CAGR requires a starting and ending financial year."
                ),
                narrative_summary="Insufficient multi-year evidence to calculate CAGR."
            )

        if y_start not in val_map or y_end not in val_map:
            missing_yr = y_start if y_start not in val_map else y_end
            return FinancialAnalyticsResponse(
                query=query,
                intent="cagr",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=[y_start, y_end],
                status="missing",
                missing_evidence_state=MissingEvidenceState(
                    company=company,
                    metric_name=metric.value,
                    requested_year=missing_yr,
                    reason=f"Year {missing_yr} required for CAGR was not found in evidence."
                ),
                narrative_summary=f"Required year FY{missing_yr} for CAGR calculation was not found in evidence."
            )

        v_start = val_map[y_start]
        v_end = val_map[y_end]

        try:
            cagr = DeterministicAnalyticsCalculator.calculate_cagr(
                val_start=v_start.raw_value,
                val_end=v_end.raw_value,
                year_start=y_start,
                year_end=y_end
            )
            narrative = (
                f"{company}'s {metric.value} CAGR from FY{y_start} to FY{y_end} was {cagr.result_value:+.2f}% "
                f"({v_start.raw_value:,.2f} to {v_end.raw_value:,.2f} {v_end.unit})."
            )
            return FinancialAnalyticsResponse(
                query=query,
                intent="cagr",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=[y_start, y_end],
                status="success",
                extracted_values=[v_start, v_end],
                calculation_records=[cagr],
                narrative_summary=narrative,
                citations=[v_start.to_dict(), v_end.to_dict()]
            )
        except ValueError as ve:
            # Guard against non-positive initial or ending values
            return FinancialAnalyticsResponse(
                query=query,
                intent="cagr",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=[y_start, y_end],
                status="error",
                narrative_summary=f"CAGR calculation refused: {ve}",
                audit_notes=[str(ve)]
            )

    def _handle_margin_analysis(
        self,
        query: str,
        company: Optional[str],
        metric: FinancialMetricType,
        years: List[int],
        items: List[EvidenceItem]
    ) -> FinancialAnalyticsResponse:
        """Handles Gross, Operating, and Net Margin analysis."""
        target_year = years[0] if years else None

        # Step 1: Attempt direct margin percentage extraction
        resp_pct = FinancialMetricExtractor.extract_from_evidence_items(
            items=items,
            metric=metric,
            company=company,
            target_year=target_year
        )
        if resp_pct.status == "success" and resp_pct.primary_value and resp_pct.primary_value.unit == "percentage":
            val = resp_pct.primary_value
            narrative = f"{company}'s {metric.value} for FY{val.financial_year} was {val.raw_value:.2f}%."
            return FinancialAnalyticsResponse(
                query=query,
                intent="margin_analysis",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=[val.financial_year],
                status="success",
                extracted_values=[val],
                narrative_summary=narrative,
                citations=[val.to_dict()]
            )

        # Step 2: Derive margin deterministically from numerator and revenue
        m_def = METRIC_DEFINITIONS.get(metric)
        num_metric = m_def.numerator_metric if m_def else "operating_income"
        den_metric = m_def.denominator_metric if m_def else "revenue"

        resp_num = FinancialMetricExtractor.extract_from_evidence_items(
            items=items, metric=num_metric, company=company, target_year=target_year
        )
        resp_den = FinancialMetricExtractor.extract_from_evidence_items(
            items=items, metric=den_metric, company=company, target_year=target_year
        )

        if resp_num.status != "success" or not resp_num.primary_value:
            return FinancialAnalyticsResponse(
                query=query,
                intent="margin_analysis",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=[target_year] if target_year else [],
                status="missing",
                missing_evidence_state=resp_num.missing_state or MissingEvidenceState(
                    company=company, metric_name=num_metric, requested_year=target_year,
                    reason=f"Numerator '{num_metric}' required for margin was not found."
                ),
                narrative_summary=f"Cannot compute {metric.value}: {num_metric} is missing from evidence."
            )

        if resp_den.status != "success" or not resp_den.primary_value:
            return FinancialAnalyticsResponse(
                query=query,
                intent="margin_analysis",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=[target_year] if target_year else [],
                status="missing",
                missing_evidence_state=resp_den.missing_state or MissingEvidenceState(
                    company=company, metric_name=den_metric, requested_year=target_year,
                    reason=f"Denominator '{den_metric}' required for margin was not found."
                ),
                narrative_summary=f"Cannot compute {metric.value}: revenue is missing from evidence."
            )

        v_num = resp_num.primary_value
        v_den = resp_den.primary_value

        try:
            margin_calc = DeterministicAnalyticsCalculator.calculate_margin(
                numerator_val=v_num.raw_value,
                revenue_val=v_den.raw_value,
                margin_name=metric.value,
                year=v_num.financial_year
            )
            narrative = (
                f"{company}'s calculated {metric.value} for FY{v_num.financial_year} was {margin_calc.result_value:.2f}% "
                f"({v_num.raw_value:,.2f} / {v_den.raw_value:,.2f} {v_den.unit})."
            )
            return FinancialAnalyticsResponse(
                query=query,
                intent="margin_analysis",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=[v_num.financial_year],
                status="success",
                extracted_values=[v_num, v_den],
                calculation_records=[margin_calc],
                narrative_summary=narrative,
                citations=[v_num.to_dict(), v_den.to_dict()]
            )
        except ZeroDivisionError as zde:
            return FinancialAnalyticsResponse(
                query=query,
                intent="margin_analysis",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=[v_num.financial_year],
                status="error",
                narrative_summary=f"Margin calculation refused: revenue is zero or near-zero.",
                audit_notes=[str(zde)]
            )

    def _handle_single_metric(
        self,
        query: str,
        company: Optional[str],
        metric: FinancialMetricType,
        years: List[int],
        items: List[EvidenceItem]
    ) -> FinancialAnalyticsResponse:
        """Handles point-in-time single metric extraction."""
        target_year = years[0] if years else None
        resp = FinancialMetricExtractor.extract_from_evidence_items(
            items=items,
            metric=metric,
            company=company,
            target_year=target_year
        )

        if resp.status == "ambiguous":
            return FinancialAnalyticsResponse(
                query=query,
                intent="single_metric",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=[target_year] if target_year else [],
                status="ambiguous",
                ambiguous_extraction_state=resp.ambiguous_state,
                narrative_summary=f"Ambiguous extraction: {resp.ambiguous_state.reason}"
            )

        if resp.status == "missing" or not resp.primary_value:
            return FinancialAnalyticsResponse(
                query=query,
                intent="single_metric",
                companies=[company] if company else [],
                metric=metric.value,
                target_years=[target_year] if target_year else [],
                status="missing",
                missing_evidence_state=resp.missing_state,
                narrative_summary=f"Financial disclosures for {company} {metric.value} in FY{target_year} were not found in evidence."
            )

        val = resp.primary_value
        narrative = f"{company}'s {metric.value} in FY{val.financial_year} was {val.raw_value:,.2f} ({val.unit})."

        return FinancialAnalyticsResponse(
            query=query,
            intent="single_metric",
            companies=[company] if company else [],
            metric=metric.value,
            target_years=[val.financial_year],
            status="success",
            extracted_values=[val],
            narrative_summary=narrative,
            citations=[val.to_dict()]
        )
