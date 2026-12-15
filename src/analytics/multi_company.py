"""
Multi-Company Financial Comparator (Stage 6)
============================================
Deterministic cross-company financial comparator consuming existing Stage 5 EvidencePack,
Phase 1 Normalizer, Phase 2 Calculator, and Phase 3 Extractor.

Guarantees:
  1. Strict Company Isolation: Evidence for each company is partitioned and processed
     completely independently before any aggregation.
  2. Multi-Year & Single-Year Support: Compares aligned financial years while preserving
     distinction between document_year and financial_year.
  3. Safe Unit Normalization: Aligns millions and billions to common magnitudes via
     Phase 1 FinancialNumberNormalizer; strictly refuses incompatible or unresolved units.
  4. Deterministic Growth Arithmetic: Computes YoY growth, absolute changes, and multi-year
     CAGR using Phase 2 DeterministicAnalyticsCalculator.
  5. Missing Data Resilience: If evidence is missing for one company or year, returns structured
     MissingEvidenceState without guessing, interpolating, or cross-contaminating.
  6. Canonical Company Naming: Adheres to Stage 5 COMPANY_ALIASES conventions.
"""

from collections import defaultdict
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any, Union, Tuple

from rag.evidence import EvidencePack, EvidenceItem
from rag.query_processor import COMPANY_ALIASES
from analytics.metric_types import FinancialMetricType
from analytics.normalizer import FinancialNumberNormalizer, NormalizedNumber
from analytics.calculator import DeterministicAnalyticsCalculator, CalculationRecord
from analytics.extractor import (
    FinancialMetricExtractor,
    ExtractedFinancialValue,
    MissingEvidenceState,
    MetricExtractionResponse
)


def canonicalize_company_name(name: str) -> str:
    """Maps company names or aliases to canonical corpus company names."""
    if not name:
        return ""
    clean = name.strip()
    lower = clean.lower()

    for canonical, aliases in COMPANY_ALIASES.items():
        if lower == canonical.lower() or lower in [a.lower() for a in aliases]:
            return canonical

    return clean


@dataclass
class CompanyMetricSeries:
    """Isolated financial metric series for a single company."""
    company: str
    metric: str
    values_by_year: Dict[int, ExtractedFinancialValue]
    aligned_values: Dict[int, float]  # Value aligned to common comparison unit
    unit: str  # Common comparison unit label (e.g. "$ million")
    calculations: List[CalculationRecord] = field(default_factory=list)
    missing_years: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "company": self.company,
            "metric": self.metric,
            "values_by_year": {k: v.to_dict() for k, v in self.values_by_year.items()},
            "aligned_values": self.aligned_values,
            "unit": self.unit,
            "calculations": [c.to_dict() for c in self.calculations],
            "missing_years": self.missing_years
        }


@dataclass
class MultiCompanyComparisonResult:
    """Structured result of a multi-company financial comparison."""
    companies: List[str]
    metric: str
    target_years: List[int]
    common_unit: str
    comparison_table: List[Dict[str, Any]]
    company_series: Dict[str, CompanyMetricSeries]
    calculation_records: List[CalculationRecord]
    provenance: List[Dict[str, Any]]
    missing_evidence: Dict[str, MissingEvidenceState] = field(default_factory=dict)
    summary_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "companies": self.companies,
            "metric": self.metric,
            "target_years": self.target_years,
            "common_unit": self.common_unit,
            "comparison_table": self.comparison_table,
            "company_series": {k: v.to_dict() for k, v in self.company_series.items()},
            "calculation_records": [c.to_dict() for c in self.calculation_records],
            "provenance": self.provenance,
            "missing_evidence": {k: v.to_dict() for k, v in self.missing_evidence.items()},
            "summary_notes": self.summary_notes
        }


class MultiCompanyComparator:
    """
    Deterministic comparative analytics engine.
    """

    @classmethod
    def compare(
        cls,
        companies: List[str],
        metric: Union[str, FinancialMetricType],
        evidence_by_company: Optional[Dict[str, Union[EvidencePack, List[EvidenceItem]]]] = None,
        unified_evidence: Optional[Union[EvidencePack, List[EvidenceItem]]] = None,
        years: Optional[List[int]] = None
    ) -> MultiCompanyComparisonResult:
        """
        Executes a deterministic multi-company financial comparison.
        Enforces company isolation, unit alignment, and audit provenance.
        """
        # 1. Validate inputs: Require at least 2 distinct companies
        canonical_companies = [canonicalize_company_name(c) for c in companies]
        unique_companies = []
        for c in canonical_companies:
            if c not in unique_companies:
                unique_companies.append(c)

        if len(unique_companies) < 2:
            raise ValueError(
                f"Multi-company comparison requires at least 2 distinct companies, got: {companies}"
            )

        metric_name = metric.value if isinstance(metric, FinancialMetricType) else str(metric).lower()

        # 2. Strict Partitioning of Evidence by Company
        isolated_evidence: Dict[str, List[EvidenceItem]] = defaultdict(list)

        if evidence_by_company:
            for raw_co, ev in evidence_by_company.items():
                can_co = canonicalize_company_name(raw_co)
                items = ev.evidence if isinstance(ev, EvidencePack) else ev
                # Filter strictly by company name
                for item in items:
                    if canonicalize_company_name(item.company) == can_co:
                        isolated_evidence[can_co].append(item)

        if unified_evidence:
            items = unified_evidence.evidence if isinstance(unified_evidence, EvidencePack) else unified_evidence
            for item in items:
                can_co = canonicalize_company_name(item.company)
                if can_co in unique_companies:
                    isolated_evidence[can_co].append(item)

        # 3. Independent Extraction per Company
        extracted_by_company: Dict[str, Dict[int, ExtractedFinancialValue]] = {}
        missing_states: Dict[str, MissingEvidenceState] = {}
        all_provenance: List[Dict[str, Any]] = []

        for co in unique_companies:
            co_items = isolated_evidence.get(co, [])
            if not co_items:
                missing_states[co] = MissingEvidenceState(
                    company=co,
                    metric_name=metric_name,
                    requested_year=years[0] if (years and len(years) == 1) else None,
                    reason=f"No evidence retrieved for company '{co}'.",
                    candidate_count=0
                )
                continue

            # Run extraction strictly on this company's isolated evidence
            resp = FinancialMetricExtractor.extract_from_evidence_items(
                items=co_items,
                metric=metric,
                company=co
            )

            if resp.status == "missing" or not resp.values:
                missing_states[co] = resp.missing_state or MissingEvidenceState(
                    company=co,
                    metric_name=metric_name,
                    requested_year=None,
                    reason=f"Metric '{metric_name}' not found in evidence for {co}."
                )
                continue

            co_vals: Dict[int, ExtractedFinancialValue] = {}
            for val in resp.values:
                # If specific years requested, filter
                if years is not None and val.financial_year not in years:
                    continue
                # If multiple values for same year, prefer higher confidence
                if val.financial_year not in co_vals or val.confidence > co_vals[val.financial_year].confidence:
                    co_vals[val.financial_year] = val
                    all_provenance.append(val.to_dict())

            if co_vals:
                extracted_by_company[co] = co_vals
            else:
                missing_states[co] = MissingEvidenceState(
                    company=co,
                    metric_name=metric_name,
                    requested_year=years[0] if (years and len(years) == 1) else None,
                    reason=f"No values found for requested years {years} for company '{co}'."
                )

        # 4. Determine Target Years and Common Unit
        if years:
            target_years = sorted(years)
        else:
            # Union of all extracted financial years across companies
            all_years = set()
            for co_vals in extracted_by_company.values():
                all_years.update(co_vals.keys())
            target_years = sorted(list(all_years))

        # Check unit compatibility across companies
        sample_values: List[ExtractedFinancialValue] = []
        for co_vals in extracted_by_company.values():
            sample_values.extend(co_vals.values())

        if not sample_values:
            # All companies missing
            return MultiCompanyComparisonResult(
                companies=unique_companies,
                metric=metric_name,
                target_years=target_years,
                common_unit="unresolved",
                comparison_table=[],
                company_series={},
                calculation_records=[],
                provenance=all_provenance,
                missing_evidence=missing_states,
                summary_notes=["No financial metric values were found for any requested company."]
            )

        # Enforce no unresolved units
        for v in sample_values:
            if not v.is_unit_resolved or v.unit == "unresolved":
                raise ValueError(
                    f"Cannot perform comparison: value for {v.company} (FY{v.financial_year}) has unresolved unit '{v.unit}'."
                )

        # Check for percentage vs currency incompatibility
        has_percentage = any(v.unit == "percentage" for v in sample_values)
        has_currency = any(v.unit in ["million", "billion", "thousand", "usd"] for v in sample_values)
        has_eps = any(v.unit == "usd_per_share" for v in sample_values)

        if has_percentage and (has_currency or has_eps):
            raise ValueError("Cannot compare percentage metrics with monetary or per-share metrics.")
        if has_eps and has_currency:
            raise ValueError("Cannot compare per-share metrics with total currency values.")

        if has_percentage:
            common_unit = "%"
        elif has_eps:
            common_unit = "$ per share"
        else:
            common_unit = "$ million"

        # 5. Build Aligned Series and Calculations per Company
        all_calculations: List[CalculationRecord] = []
        company_series: Dict[str, CompanyMetricSeries] = {}

        for co in unique_companies:
            co_vals = extracted_by_company.get(co, {})
            aligned_vals: Dict[int, float] = {}
            co_calcs: List[CalculationRecord] = []
            missing_yrs: List[int] = []

            for yr in target_years:
                if yr in co_vals:
                    val_obj = co_vals[yr]
                    # Align value to common_unit
                    if common_unit == "%" or common_unit == "$ per share":
                        aligned_vals[yr] = val_obj.raw_value
                    else:
                        # Convert to target magnitude: $ million
                        if val_obj.normalized_usd is not None:
                            aligned_vals[yr] = round(val_obj.normalized_usd / 1e6, 2)
                        elif val_obj.unit == "million":
                            aligned_vals[yr] = val_obj.raw_value
                        elif val_obj.unit == "billion":
                            aligned_vals[yr] = round(val_obj.raw_value * 1000.0, 2)
                        elif val_obj.unit == "thousand":
                            aligned_vals[yr] = round(val_obj.raw_value / 1000.0, 2)
                        else:
                            aligned_vals[yr] = val_obj.raw_value
                else:
                    missing_yrs.append(yr)

            # Perform Growth Calculations for this company across sorted years
            sorted_avail_yrs = sorted(aligned_vals.keys())
            if len(sorted_avail_yrs) >= 2:
                # YoY / Consecutive growth
                for i in range(len(sorted_avail_yrs) - 1):
                    y_prev = sorted_avail_yrs[i]
                    y_curr = sorted_avail_yrs[i + 1]
                    v_prev = aligned_vals[y_prev]
                    v_curr = aligned_vals[y_curr]

                    # YoY Growth
                    yoy = DeterministicAnalyticsCalculator.calculate_yoy_growth(
                        val_prior=v_prev,
                        val_current=v_curr,
                        year_prior=y_prev,
                        year_current=y_curr,
                        unit_label=common_unit
                    )
                    yoy.context_notes.append(f"Company: {co}")
                    co_calcs.append(yoy)
                    all_calculations.append(yoy)

                    # Absolute change
                    diff = DeterministicAnalyticsCalculator.calculate_absolute_change(
                        val_prior=v_prev,
                        val_current=v_curr,
                        year_prior=y_prev,
                        year_current=y_curr,
                        unit_label=common_unit
                    )
                    diff.context_notes.append(f"Company: {co}")
                    co_calcs.append(diff)
                    all_calculations.append(diff)

                # Multi-year CAGR (if span >= 2 years and end > start)
                y_start = sorted_avail_yrs[0]
                y_end = sorted_avail_yrs[-1]
                if y_end - y_start >= 2:
                    v_start = aligned_vals[y_start]
                    v_end = aligned_vals[y_end]
                    try:
                        cagr = DeterministicAnalyticsCalculator.calculate_cagr(
                            val_start=v_start,
                            val_end=v_end,
                            year_start=y_start,
                            year_end=y_end
                        )
                        cagr.context_notes.append(f"Company: {co}")
                        co_calcs.append(cagr)
                        all_calculations.append(cagr)
                    except ValueError as err:
                        # Non-positive values: document refusal cleanly
                        calc_rec = CalculationRecord(
                            calculation_type="cagr_refusal",
                            formula="cagr_undefined_for_non_positive",
                            result_value=0.0,
                            result_unit="%",
                            operands={f"FY_{y_start}": v_start, f"FY_{y_end}": v_end},
                            formatted_explanation=f"CAGR refused for {co}: {err}",
                            context_notes=[str(err)]
                        )
                        co_calcs.append(calc_rec)
                        all_calculations.append(calc_rec)

            company_series[co] = CompanyMetricSeries(
                company=co,
                metric=metric_name,
                values_by_year=co_vals,
                aligned_values=aligned_vals,
                unit=common_unit,
                calculations=co_calcs,
                missing_years=missing_yrs
            )

        # 6. Build Cross-Company Comparison Table
        comparison_table: List[Dict[str, Any]] = []
        for yr in target_years:
            row: Dict[str, Any] = {"financial_year": yr}
            for co in unique_companies:
                series = company_series.get(co)
                row[co] = series.aligned_values.get(yr) if series else None

            # Calculate pairwise difference and ratio if exactly 2 companies
            if len(unique_companies) == 2:
                co1, co2 = unique_companies[0], unique_companies[1]
                v1, v2 = row[co1], row[co2]
                if v1 is not None and v2 is not None:
                    row["difference"] = round(v1 - v2, 2)
                    if abs(v2) > 1e-9:
                        row["ratio"] = round(v1 / v2, 2)
                    else:
                        row["ratio"] = None
                else:
                    row["difference"] = None
                    row["ratio"] = None

            comparison_table.append(row)

        notes = [
            f"Compared {len(unique_companies)} companies across {len(target_years)} financial years.",
            f"Standardized reporting magnitude to: {common_unit}."
        ]
        if missing_states:
            for m_co, m_state in missing_states.items():
                notes.append(f"Missing evidence for {m_co}: {m_state.reason}")

        return MultiCompanyComparisonResult(
            companies=unique_companies,
            metric=metric_name,
            target_years=target_years,
            common_unit=common_unit,
            comparison_table=comparison_table,
            company_series=company_series,
            calculation_records=all_calculations,
            provenance=all_provenance,
            missing_evidence=missing_states,
            summary_notes=notes
        )
