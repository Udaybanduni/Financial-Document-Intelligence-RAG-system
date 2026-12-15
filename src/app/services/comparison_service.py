"""
Company Comparison Service (Stage 10 - Phase 4)
================================================
Service facade connecting the Streamlit Company Comparison UI to the frozen
Stage 6 MultiCompanyComparator.

Responsibilities:
  - Validate company selections (enforcing at least 2 distinct companies)
  - Validate requested financial years and metrics
  - Retrieve strictly partitioned, company-isolated evidence items
  - Invoke the authoritative Stage 6 MultiCompanyComparator.compare()
  - Return structured multi-company comparison results
  - Surface missing evidence, ambiguous evidence, and unit safeguards without guessing

Guarantees:
  - Zero financial formulas in this service.
  - Zero custom extraction or normalization logic.
  - Strict company evidence isolation (Apple evidence -> Apple only; Microsoft evidence -> Microsoft only).
  - 100% deterministic calculation delegation to Stage 6.
"""

import logging
from typing import Dict, Any, Optional, List, Union

try:
    from analytics.multi_company import (
        MultiCompanyComparator,
        MultiCompanyComparisonResult,
        canonicalize_company_name
    )
    from analytics.metric_types import FinancialMetricType
    from analytics.calculator import CalculationRecord
    from analytics.extractor import ExtractedFinancialValue, MissingEvidenceState
    from rag.evidence import EvidenceItem, EvidencePack
    from app.services.analytics_service import (
        get_audited_reference_evidence,
        load_company_corpus_chunks,
        AnalyticsService
    )
except ImportError:
    from src.analytics.multi_company import (
        MultiCompanyComparator,
        MultiCompanyComparisonResult,
        canonicalize_company_name
    )
    from src.analytics.metric_types import FinancialMetricType
    from src.analytics.calculator import CalculationRecord
    from src.analytics.extractor import ExtractedFinancialValue, MissingEvidenceState
    from src.rag.evidence import EvidenceItem, EvidencePack
    from src.app.services.analytics_service import (
        get_audited_reference_evidence,
        load_company_corpus_chunks,
        AnalyticsService
    )

logger = logging.getLogger(__name__)


class ComparisonService:
    """
    Presentation-tier service facade for deterministic multi-company financial comparisons.
    Enforces validation, company isolation, and Stage 6 safeguard propagation.
    """

    @staticmethod
    def map_metric_to_term(metric_name: str) -> str:
        """Translates UI metric names to canonical Stage 6 metric identifiers."""
        m_lower = (metric_name or "").lower().strip()
        mapping = {
            "revenue": "revenue",
            "total revenue": "revenue",
            "net sales": "revenue",
            "total net sales": "revenue",
            "gross profit": "gross profit",
            "operating income": "operating income",
            "operating profit": "operating income",
            "net income": "net income",
            "diluted eps": "diluted eps",
            "eps": "diluted eps",
            "operating cash flow": "operating cash flow",
            "research & development": "research and development",
            "r&d": "research and development",
            "gross margin": "gross margin",
            "operating margin": "operating margin",
            "net margin": "net margin",
            "segment revenue": "segment revenue"
        }
        return mapping.get(m_lower, metric_name)

    @staticmethod
    def get_evidence_for_company(company: str) -> List[EvidenceItem]:
        """
        Retrieves evidence items strictly isolated for the specified company.
        Prioritizes audited reference disclosures before falling back to general corpus chunks.
        """
        audited = get_audited_reference_evidence(company)
        if audited:
            return audited
        return load_company_corpus_chunks(company)

    def compare(
        self,
        company_a: str,
        company_b: str,
        metric: str,
        years: Optional[List[int]] = None,
        comparison_type: str = "Absolute Value",
        evidence_by_company: Optional[Dict[str, Union[EvidencePack, List[EvidenceItem]]]] = None,
        unified_evidence: Optional[Union[EvidencePack, List[EvidenceItem]]] = None
    ) -> Dict[str, Any]:
        """
        Executes a deterministic comparison between two companies for the given metric and years.
        Surfaces structured validation, missing evidence, ambiguous evidence, and unit safeguards.
        """
        # 1. Validate Company Inputs
        if not company_a or not company_b or company_a.startswith("---") or company_b.startswith("---"):
            return {
                "status": "invalid_input",
                "narrative_summary": "Please select two valid companies to compare.",
                "companies": [c for c in [company_a, company_b] if c and not c.startswith("---")],
                "metric": metric,
                "target_years": years or [],
                "common_unit": "N/A",
                "comparison_table": [],
                "company_series": {},
                "calculation_records": [],
                "provenance": [],
                "missing_evidence": {},
                "summary_notes": ["Company selection is incomplete."],
                "ui_parameters": {
                    "company_a": company_a,
                    "company_b": company_b,
                    "metric": metric,
                    "years": years or [],
                    "comparison_type": comparison_type
                }
            }

        can_a = canonicalize_company_name(company_a)
        can_b = canonicalize_company_name(company_b)

        if can_a.lower() == can_b.lower():
            return {
                "status": "invalid_input",
                "narrative_summary": "Invalid Comparison: Please select two different companies.",
                "companies": [company_a, company_b],
                "metric": metric,
                "target_years": years or [],
                "common_unit": "N/A",
                "comparison_table": [],
                "company_series": {},
                "calculation_records": [],
                "provenance": [],
                "missing_evidence": {},
                "summary_notes": ["Comparison aborted: Company A and Company B resolve to the same corporate entity."],
                "ui_parameters": {
                    "company_a": company_a,
                    "company_b": company_b,
                    "metric": metric,
                    "years": years or [],
                    "comparison_type": comparison_type
                }
            }

        # 2. Validate Metric Input
        if not metric:
            return {
                "status": "invalid_input",
                "narrative_summary": "Please select a financial metric to compare.",
                "companies": [can_a, can_b],
                "metric": "",
                "target_years": years or [],
                "common_unit": "N/A",
                "comparison_table": [],
                "company_series": {},
                "calculation_records": [],
                "provenance": [],
                "missing_evidence": {},
                "summary_notes": ["Metric selection is missing."],
                "ui_parameters": {
                    "company_a": company_a,
                    "company_b": company_b,
                    "metric": metric,
                    "years": years or [],
                    "comparison_type": comparison_type
                }
            }

        # 3. Validate Years Input
        if years is not None and len(years) == 0:
            return {
                "status": "invalid_input",
                "narrative_summary": "Please select at least one financial year.",
                "companies": [can_a, can_b],
                "metric": metric,
                "target_years": [],
                "common_unit": "N/A",
                "comparison_table": [],
                "company_series": {},
                "calculation_records": [],
                "provenance": [],
                "missing_evidence": {},
                "summary_notes": ["At least one financial year must be selected."],
                "ui_parameters": {
                    "company_a": company_a,
                    "company_b": company_b,
                    "metric": metric,
                    "years": [],
                    "comparison_type": comparison_type
                }
            }

        sorted_years = sorted(years) if years else None

        # 4. Strictly Isolated Evidence Assembly
        isolated_evidence_dict: Dict[str, List[EvidenceItem]] = {}
        if evidence_by_company:
            for k, v in evidence_by_company.items():
                items = v.evidence if isinstance(v, EvidencePack) else v
                can_k = canonicalize_company_name(k)
                isolated_evidence_dict[can_k] = [
                    item for item in items if canonicalize_company_name(item.company) == can_k
                ]
        elif unified_evidence:
            items = unified_evidence.evidence if isinstance(unified_evidence, EvidencePack) else unified_evidence
            for item in items:
                can_item_co = canonicalize_company_name(item.company)
                if can_item_co in [can_a, can_b]:
                    if can_item_co not in isolated_evidence_dict:
                        isolated_evidence_dict[can_item_co] = []
                    isolated_evidence_dict[can_item_co].append(item)
        else:
            # Load evidence strictly per company
            isolated_evidence_dict[can_a] = self.get_evidence_for_company(company_a)
            isolated_evidence_dict[can_b] = self.get_evidence_for_company(company_b)

        # 5. Execute Stage 6 MultiCompanyComparator.compare()
        canonical_metric = self.map_metric_to_term(metric)

        try:
            stage6_result: MultiCompanyComparisonResult = MultiCompanyComparator.compare(
                companies=[company_a, company_b],
                metric=canonical_metric,
                evidence_by_company=isolated_evidence_dict,
                years=sorted_years
            )
        except ValueError as val_err:
            logger.warning(f"Stage 6 MultiCompanyComparator safeguard refusal: {val_err}")
            err_msg = str(val_err)
            return {
                "status": "error",
                "narrative_summary": f"Financial Comparison Safeguard Enforced: {err_msg}",
                "companies": [can_a, can_b],
                "metric": metric,
                "target_years": sorted_years or [],
                "common_unit": "unresolved",
                "comparison_table": [],
                "company_series": {},
                "calculation_records": [],
                "provenance": [],
                "missing_evidence": {},
                "summary_notes": [err_msg],
                "audit_notes": [err_msg],
                "ui_parameters": {
                    "company_a": company_a,
                    "company_b": company_b,
                    "metric": metric,
                    "years": sorted_years or [],
                    "comparison_type": comparison_type
                }
            }
        except Exception as exc:
            logger.error(f"Unexpected error in MultiCompanyComparator: {exc}")
            err_msg = str(exc)
            return {
                "status": "error",
                "narrative_summary": f"Comparison Engine Error: {err_msg}",
                "companies": [can_a, can_b],
                "metric": metric,
                "target_years": sorted_years or [],
                "common_unit": "error",
                "comparison_table": [],
                "company_series": {},
                "calculation_records": [],
                "provenance": [],
                "missing_evidence": {},
                "summary_notes": [err_msg],
                "audit_notes": [err_msg],
                "ui_parameters": {
                    "company_a": company_a,
                    "company_b": company_b,
                    "metric": metric,
                    "years": sorted_years or [],
                    "comparison_type": comparison_type
                }
            }

        # 6. Parse and Formulate Structured Result
        res_dict = stage6_result.to_dict()
        res_dict["ui_parameters"] = {
            "company_a": can_a,
            "company_b": can_b,
            "metric": metric,
            "years": stage6_result.target_years,
            "comparison_type": comparison_type
        }

        # Check for Missing Evidence across companies
        missing_states = stage6_result.missing_evidence
        missing_reasons = []
        if missing_states:
            for m_co, m_state in missing_states.items():
                m_reason = m_state.reason if hasattr(m_state, "reason") else str(m_state.get("reason", ""))
                missing_reasons.append(f"{m_co}: {m_reason}")

        # Check for missing years within series
        for co, series in stage6_result.company_series.items():
            if series.missing_years:
                yrs_str = ", ".join(f"FY{y}" for y in series.missing_years)
                missing_reasons.append(f"{co} is missing evidence for {yrs_str}.")

        # Determine Effective Status and Narrative Summary
        has_any_values = any(
            any(v is not None for v in [row.get(can_a), row.get(can_b)])
            for row in stage6_result.comparison_table
        )

        has_both_values_for_at_least_one_year = any(
            row.get(can_a) is not None and row.get(can_b) is not None
            for row in stage6_result.comparison_table
        )

        if missing_states or not has_both_values_for_at_least_one_year:
            # If missing evidence prevents comparative pairing
            res_dict["status"] = "missing"
            if missing_reasons:
                res_dict["narrative_summary"] = (
                    f"Insufficient Comparative Evidence: {'; '.join(missing_reasons)}"
                )
            else:
                res_dict["narrative_summary"] = (
                    f"Insufficient comparative evidence for requested years {stage6_result.target_years}."
                )
        elif not has_any_values:
            res_dict["status"] = "missing"
            res_dict["narrative_summary"] = "No financial evidence found for any selected company."
        else:
            res_dict["status"] = "success"
            # Build Executive Narrative Summary from Authoritative Data
            summary_parts = []
            if stage6_result.target_years:
                latest_yr = max(stage6_result.target_years)
                latest_row = next((r for r in stage6_result.comparison_table if r.get("financial_year") == latest_yr), None)
                if latest_row and latest_row.get(can_a) is not None and latest_row.get(can_b) is not None:
                    v_a = latest_row[can_a]
                    v_b = latest_row[can_b]
                    diff = latest_row.get("difference")
                    unit = stage6_result.common_unit
                    diff_str = f"{abs(diff):,.2f} {unit}" if diff is not None else "N/A"
                    leader = can_a if (diff is not None and diff > 0) else can_b
                    follower = can_b if leader == can_a else can_a
                    summary_parts.append(
                        f"In FY{latest_yr}, {leader} reported {max(v_a, v_b):,.1f} {unit} compared to "
                        f"{min(v_a, v_b):,.1f} {unit} for {follower} (variance: {diff_str})."
                    )

            if not summary_parts:
                summary_parts.append(
                    f"Comparison completed for {can_a} vs {can_b} across {len(stage6_result.target_years)} financial years."
                )
            res_dict["narrative_summary"] = " ".join(summary_parts)

        return res_dict
