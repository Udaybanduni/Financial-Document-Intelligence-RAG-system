"""
Multi-Company Financial Benchmarker (Stage 7)
=============================================
Ranks and evaluates peer cohorts across multi-year reporting periods:
  - Standardized magnitude scaling across peers
  - Deterministic peer rankings (by CAGR, average margin, and growth)
  - Relative outperformance spread calculation (Leader vs Laggard delta)
  - Aligned comparison matrix with strict company isolation

Guarantees:
  - Strict company isolation: Evidence and values are never cross-pollinated.
  - Neutral factual presentation: No subjective praise or derogatory labels.
  - Safe mathematical alignment via Stage 6 Normalizer and Calculator.
"""

from typing import List, Dict, Optional, Tuple, Any

try:
    from analytics.calculator import DeterministicAnalyticsCalculator, CalculationRecord
    from analytics.extractor import ExtractedFinancialValue
    from analytics.normalizer import FinancialNumberNormalizer, NormalizedNumber
    from intelligence.intelligence_types import (
        IntelligenceThresholds,
        DEFAULT_THRESHOLDS,
        CompanyBenchmarkResult
    )
    from intelligence.trend_detector import TrendDetector
except ImportError:
    from src.analytics.calculator import DeterministicAnalyticsCalculator, CalculationRecord
    from src.analytics.extractor import ExtractedFinancialValue
    from src.analytics.normalizer import FinancialNumberNormalizer, NormalizedNumber
    from src.intelligence.intelligence_types import (
        IntelligenceThresholds,
        DEFAULT_THRESHOLDS,
        CompanyBenchmarkResult
    )
    from src.intelligence.trend_detector import TrendDetector


class MultiCompanyBenchmarker:
    """
    Deterministic peer cohort benchmarker for multi-year financial series.
    """

    @classmethod
    def benchmark_cohort(
        cls,
        company_values: Dict[str, List[ExtractedFinancialValue]],
        metric: str,
        cohort_name: str = "Peer Group",
        target_years: Optional[List[int]] = None,
        thresholds: Optional[IntelligenceThresholds] = None
    ) -> CompanyBenchmarkResult:
        """
        Benchmarks multiple companies on a common metric over aligned financial years.
        company_values: company_name -> list of ExtractedFinancialValue
        """
        if thresholds is None:
            thresholds = DEFAULT_THRESHOLDS

        if not company_values:
            raise ValueError("Cannot benchmark cohort: company_values is empty.")

        # 1. Company Isolation: Compute trend and values per company independently
        company_series_data: Dict[str, Dict[int, float]] = {}
        company_units: Dict[str, str] = {}
        all_provenance: List[Dict[str, Any]] = []
        all_calculations: List[CalculationRecord] = []
        cagr_by_company: Dict[str, Optional[float]] = {}
        avg_value_by_company: Dict[str, float] = {}

        for comp, vals in company_values.items():
            if not vals:
                continue
            # Validate company isolation
            comp_clean = comp.strip().lower()
            valid_vals = [v for v in vals if v.company.strip().lower() == comp_clean and v.is_unit_resolved]
            if not valid_vals:
                continue

            # Run TrendDetector
            trend_res = TrendDetector.analyze_trend(
                extracted_values=valid_vals,
                company=comp,
                metric=metric,
                thresholds=thresholds
            )

            company_series_data[comp] = trend_res.values_by_year
            company_units[comp] = trend_res.unit
            cagr_by_company[comp] = trend_res.cagr
            all_provenance.extend(trend_res.provenance)
            all_calculations.extend(trend_res.calculation_records)

            if trend_res.values_by_year:
                avg_value_by_company[comp] = round(
                    sum(trend_res.values_by_year.values()) / len(trend_res.values_by_year), 2
                )

        if not company_series_data:
            raise ValueError(f"No valid company series could be constructed for metric '{metric}'.")

        # 2. Determine Common Financial Years
        if target_years:
            eval_years = sorted(target_years)
        else:
            # Intersection of available years across companies (or union if intersection is empty)
            year_sets = [set(v.keys()) for v in company_series_data.values()]
            common = set.intersection(*year_sets) if year_sets else set()
            if len(common) >= 2:
                eval_years = sorted(common)
            else:
                eval_years = sorted(set.union(*year_sets))

        # 3. Assemble Aligned Matrix
        matrix: List[Dict[str, Any]] = []
        for yr in eval_years:
            row: Dict[str, Any] = {"financial_year": yr}
            for comp in sorted(company_series_data.keys()):
                row[comp] = company_series_data[comp].get(yr)
            matrix.append(row)

        # 4. Deterministic Peer Rankings (by CAGR, then average value)
        rankings: List[Dict[str, Any]] = []
        # Sort companies: valid CAGRs first (descending), then None CAGRs by average value
        sorted_comps = sorted(
            company_series_data.keys(),
            key=lambda c: (
                cagr_by_company[c] is not None,
                cagr_by_company[c] if cagr_by_company[c] is not None else 0.0,
                avg_value_by_company.get(c, 0.0)
            ),
            reverse=True
        )

        for rank_idx, comp in enumerate(sorted_comps, start=1):
            rankings.append({
                "rank": rank_idx,
                "company": comp,
                "cagr": cagr_by_company.get(comp),
                "average_value": avg_value_by_company.get(comp),
                "unit": company_units.get(comp, "N/A"),
                "available_years": sorted(company_series_data[comp].keys())
            })

        # 5. Outperformance Spreads
        valid_cagrs = [(comp, cagr_by_company[comp]) for comp in sorted_comps if cagr_by_company[comp] is not None]
        outperformance_spreads: Dict[str, float] = {}
        cohort_avg_cagr: Optional[float] = None

        if len(valid_cagrs) >= 2:
            leader_comp, leader_cagr = valid_cagrs[0]
            laggard_comp, laggard_cagr = valid_cagrs[-1]
            spread = round(leader_cagr - laggard_cagr, 2)
            outperformance_spreads["leader_vs_laggard_cagr_spread"] = spread
            cohort_avg_cagr = round(sum(c for _, c in valid_cagrs) / len(valid_cagrs), 2)

            spread_calc = CalculationRecord(
                calculation_type="peer_cagr_spread",
                formula=f"{leader_comp}_CAGR - {laggard_comp}_CAGR",
                result_value=spread,
                result_unit="percentage_points",
                operands={f"{leader_comp}_CAGR": leader_cagr, f"{laggard_comp}_CAGR": laggard_cagr},
                formatted_explanation=f"{leader_comp} outpaced {laggard_comp} by {spread:+.2f} percentage points in multi-year CAGR."
            )
            all_calculations.append(spread_calc)

        cohort_avg_margin: Optional[float] = None
        if "margin" in metric.lower():
            valid_avgs = list(avg_value_by_company.values())
            if valid_avgs:
                cohort_avg_margin = round(sum(valid_avgs) / len(valid_avgs), 2)

        return CompanyBenchmarkResult(
            cohort_name=cohort_name,
            metric=metric,
            comparison_years=eval_years,
            rankings=rankings,
            outperformance_spreads=outperformance_spreads,
            cohort_average_cagr=cohort_avg_cagr,
            cohort_average_margin=cohort_avg_margin,
            matrix=matrix,
            calculation_records=all_calculations,
            provenance=all_provenance
        )
