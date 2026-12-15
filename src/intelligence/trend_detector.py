"""
Deterministic Financial Trend Detector (Stage 7)
=================================================
Analyzes multi-year time series for a single company and metric:
  - Trajectory classification (sustained growth, sustained decline, plateau, etc.)
  - Consecutive-interval AAGR (Average Annual Growth Rate)
  - Multi-year compound growth (CAGR)
  - Momentum & acceleration/deceleration dynamics
  - Turning points & inflection detection

Guarantees:
  - Centralized thresholds via IntelligenceThresholds.
  - Consecutive-interval AAGR: Missing intermediary years are never treated as annual steps.
  - Unresolved unit protection: Rejects numbers without reliable unit denominations.
  - Non-positive CAGR safety: Suppresses CAGR if start or end value <= 0.
  - Company isolation: Verifies single-entity integrity across all datapoints.
"""

from typing import List, Dict, Optional, Tuple, Any

try:
    from analytics.calculator import DeterministicAnalyticsCalculator, CalculationRecord
    from analytics.extractor import ExtractedFinancialValue
    from analytics.normalizer import FinancialNumberNormalizer, NormalizedNumber
    from intelligence.intelligence_types import (
        IntelligenceThresholds,
        DEFAULT_THRESHOLDS,
        TrendClassification,
        TurningPoint,
        TrendResult
    )
except ImportError:
    from src.analytics.calculator import DeterministicAnalyticsCalculator, CalculationRecord
    from src.analytics.extractor import ExtractedFinancialValue
    from src.analytics.normalizer import FinancialNumberNormalizer, NormalizedNumber
    from src.intelligence.intelligence_types import (
        IntelligenceThresholds,
        DEFAULT_THRESHOLDS,
        TrendClassification,
        TurningPoint,
        TrendResult
    )


class TrendDetector:
    """
    Deterministic trend and trajectory detector for financial metrics.
    """

    @classmethod
    def analyze_trend(
        cls,
        extracted_values: List[ExtractedFinancialValue],
        company: str,
        metric: str,
        thresholds: Optional[IntelligenceThresholds] = None
    ) -> TrendResult:
        """
        Analyzes a multi-year time-series of ExtractedFinancialValues.
        """
        if thresholds is None:
            thresholds = DEFAULT_THRESHOLDS

        if not extracted_values:
            raise ValueError(f"Cannot analyze trend for {company} {metric}: no extracted values provided.")

        # 1. Company Isolation & Integrity Validation
        company_clean = company.strip().lower()
        filtered_values: List[ExtractedFinancialValue] = []
        for v in extracted_values:
            if v.company.strip().lower() != company_clean:
                continue
            # Check unit resolution
            if not v.is_unit_resolved or v.unit.lower() == "unresolved":
                raise ValueError(
                    f"Unresolved unit detected for {v.company} in financial year {v.financial_year}. "
                    f"Raw token: '{v.raw_token}'. Calculation refused."
                )
            filtered_values.append(v)

        if not filtered_values:
            raise ValueError(f"No valid values matching company '{company}' found in extracted items.")

        # Deduplicate by financial_year (preferring highest confidence)
        by_year: Dict[int, ExtractedFinancialValue] = {}
        for v in sorted(filtered_values, key=lambda x: x.confidence, reverse=True):
            if v.financial_year not in by_year:
                by_year[v.financial_year] = v

        sorted_years = sorted(by_year.keys())
        values_by_year: Dict[int, float] = {y: by_year[y].raw_value for y in sorted_years}
        common_unit = by_year[sorted_years[0]].unit

        # 2. Identify Valid Consecutive Annual Intervals
        consecutive_intervals: List[Tuple[int, int]] = []
        annual_growth_rates: Dict[int, float] = {}
        calculation_records: List[CalculationRecord] = []
        provenance_records: List[Dict[str, Any]] = [by_year[y].to_dict() for y in sorted_years]

        for i in range(1, len(sorted_years)):
            y_prev = sorted_years[i - 1]
            y_curr = sorted_years[i]
            if y_curr - y_prev == 1:
                consecutive_intervals.append((y_prev, y_curr))
                v_prev = values_by_year[y_prev]
                v_curr = values_by_year[y_curr]
                try:
                    rec = DeterministicAnalyticsCalculator.calculate_yoy_growth(
                        val_prior=v_prev,
                        val_current=v_curr,
                        year_prior=y_prev,
                        year_current=y_curr,
                        unit_label=common_unit
                    )
                    annual_growth_rates[y_curr] = rec.result_value
                    calculation_records.append(rec)
                except ZeroDivisionError:
                    # Base value is 0.0, cannot compute YoY
                    annual_growth_rates[y_curr] = 0.0

        # 3. Compute AAGR exclusively over valid consecutive intervals
        aagr: Optional[float] = None
        if consecutive_intervals and len(annual_growth_rates) > 0:
            aagr = round(sum(annual_growth_rates.values()) / len(consecutive_intervals), 2)

        # 4. Compute CAGR across overall available span
        cagr: Optional[float] = None
        if len(sorted_years) >= thresholds.min_years_for_growth:
            y_start = sorted_years[0]
            y_end = sorted_years[-1]
            v_start = values_by_year[y_start]
            v_end = values_by_year[y_end]
            if v_start > 0 and v_end > 0 and y_end > y_start:
                try:
                    cagr_rec = DeterministicAnalyticsCalculator.calculate_cagr(
                        val_start=v_start,
                        val_end=v_end,
                        year_start=y_start,
                        year_end=y_end
                    )
                    cagr = cagr_rec.result_value
                    calculation_records.append(cagr_rec)
                except ValueError:
                    cagr = None

        # 5. Compute Acceleration Dynamics
        acceleration_by_year: Dict[int, float] = {}
        for i in range(2, len(sorted_years)):
            y_p2 = sorted_years[i - 2]
            y_p1 = sorted_years[i - 1]
            y_curr = sorted_years[i]
            if y_curr - y_p1 == 1 and y_p1 - y_p2 == 1:
                if y_curr in annual_growth_rates and y_p1 in annual_growth_rates:
                    diff_g = annual_growth_rates[y_curr] - annual_growth_rates[y_p1]
                    acceleration_by_year[y_curr] = round(diff_g, 2)

        is_accelerating = any(
            acc > thresholds.acceleration_epsilon for acc in acceleration_by_year.values()
        )

        # 6. Turning Point Detection
        turning_points: List[TurningPoint] = []
        for i in range(1, len(sorted_years)):
            y_prev = sorted_years[i - 1]
            y_curr = sorted_years[i]
            v_prev = values_by_year[y_prev]
            v_curr = values_by_year[y_curr]

            # Polarity turnaround / downturn
            if v_prev < 0 and v_curr > 0:
                turning_points.append(TurningPoint(
                    financial_year=y_curr,
                    inflection_type="profit_turnaround",
                    prior_value=v_prev,
                    current_value=v_curr,
                    prior_growth_rate=annual_growth_rates.get(y_prev),
                    current_growth_rate=annual_growth_rates.get(y_curr),
                    description=f"Turnaround from net loss ({v_prev:,.2f}) in {y_prev} to net profit ({v_curr:,.2f}) in {y_curr}."
                ))
            elif v_prev > 0 and v_curr < 0:
                turning_points.append(TurningPoint(
                    financial_year=y_curr,
                    inflection_type="loss_downturn",
                    prior_value=v_prev,
                    current_value=v_curr,
                    prior_growth_rate=annual_growth_rates.get(y_prev),
                    current_growth_rate=annual_growth_rates.get(y_curr),
                    description=f"Downturn from net profit ({v_prev:,.2f}) in {y_prev} to net loss ({v_curr:,.2f}) in {y_curr}."
                ))

            # Directional inflection over consecutive intervals
            if i >= 2 and (y_curr - y_prev == 1) and (y_prev - sorted_years[i - 2] == 1):
                y_p2 = sorted_years[i - 2]
                g_prev = annual_growth_rates.get(y_prev)
                g_curr = annual_growth_rates.get(y_curr)
                if g_prev is not None and g_curr is not None:
                    # Peak inflection
                    if g_prev >= thresholds.trend_epsilon and g_curr <= -thresholds.trend_epsilon:
                        turning_points.append(TurningPoint(
                            financial_year=y_curr,
                            inflection_type="peak",
                            prior_value=v_prev,
                            current_value=v_curr,
                            prior_growth_rate=g_prev,
                            current_growth_rate=g_curr,
                            description=f"Growth peak inflection in {y_prev}: growth inverted from {g_prev:+.2f}% to {g_curr:+.2f}% in {y_curr}."
                        ))
                    # Trough inflection
                    elif g_prev <= -thresholds.trend_epsilon and g_curr >= thresholds.trend_epsilon:
                        turning_points.append(TurningPoint(
                            financial_year=y_curr,
                            inflection_type="trough",
                            prior_value=v_prev,
                            current_value=v_curr,
                            prior_growth_rate=g_prev,
                            current_growth_rate=g_curr,
                            description=f"Growth trough inflection in {y_prev}: growth recovered from {g_prev:+.2f}% to {g_curr:+.2f}% in {y_curr}."
                        ))
                    # Large growth jump turnaround
                    elif g_prev < -thresholds.turnaround_growth_threshold and g_curr > thresholds.turnaround_growth_threshold:
                        if not any(tp.financial_year == y_curr and tp.inflection_type == "profit_turnaround" for tp in turning_points):
                            turning_points.append(TurningPoint(
                                financial_year=y_curr,
                                inflection_type="growth_turnaround",
                                prior_value=v_prev,
                                current_value=v_curr,
                                prior_growth_rate=g_prev,
                                current_growth_rate=g_curr,
                                description=f"Growth turnaround in {y_curr}: growth accelerated from {g_prev:+.2f}% to {g_curr:+.2f}%."
                            ))

        # 7. Deterministic Trajectory Classification
        if len(sorted_years) < thresholds.min_years_for_trend or len(consecutive_intervals) < 2:
            classification = TrendClassification.INSUFFICIENT_DATA
        else:
            rates = list(annual_growth_rates.values())
            # 1. Turnaround (polarity shift or large growth reversal)
            if any(tp.inflection_type in ["profit_turnaround", "growth_turnaround"] for tp in turning_points):
                classification = TrendClassification.TURNAROUND_RECOVERY
            # 2. Downturn (polarity shift from profit to loss)
            elif any(tp.inflection_type in ["loss_downturn"] for tp in turning_points):
                classification = TrendClassification.DOWNTURN_REVERSAL
            # 3. Stable plateau (all within epsilon)
            elif all(abs(r) <= thresholds.trend_epsilon for r in rates):
                classification = TrendClassification.STABLE_PLATEAU
            # 4. Growth slowdown (all positive, but each consecutive period slows by at least trend_epsilon)
            elif (
                all(r > 0 for r in rates)
                and len(rates) >= 2
                and all(rates[j] < rates[j - 1] - thresholds.trend_epsilon for j in range(1, len(rates)))
            ):
                classification = TrendClassification.GROWTH_SLOWDOWN
            # 5. Sustained growth (all positive without consecutive slowdown)
            elif all(r > thresholds.trend_epsilon for r in rates):
                classification = TrendClassification.SUSTAINED_GROWTH
            # 6. Sustained decline (all negative)
            elif all(r < -thresholds.trend_epsilon for r in rates):
                classification = TrendClassification.SUSTAINED_DECLINE
            # 7. Mixed / Cyclical
            else:
                classification = TrendClassification.CYCLICAL_MIXED

        # 8. Assemble Grounded Summary
        summary_parts = [
            f"{company} {metric} across {len(sorted_years)} years ({sorted_years[0]}–{sorted_years[-1]}):",
            f"values moved from {values_by_year[sorted_years[0]]:,.0f} to {values_by_year[sorted_years[-1]]:,.0f} {common_unit}.",
            f"Classification: {classification.value}."
        ]
        if cagr is not None:
            summary_parts.append(f"CAGR: {cagr:+.2f}%.")
        if aagr is not None:
            summary_parts.append(f"AAGR: {aagr:+.2f}% (over {len(consecutive_intervals)} consecutive intervals).")
        elif not consecutive_intervals:
            summary_parts.append("AAGR: undefined (no consecutive annual reporting intervals available).")

        if turning_points:
            summary_parts.append(f"Turning points detected in: {', '.join(str(tp.financial_year) for tp in turning_points)}.")

        summary_text = " ".join(summary_parts)

        return TrendResult(
            company=company,
            metric=metric,
            years=sorted_years,
            values_by_year=values_by_year,
            unit=common_unit,
            classification=classification,
            cagr=cagr,
            aagr=aagr,
            consecutive_intervals=consecutive_intervals,
            annual_growth_rates=annual_growth_rates,
            acceleration_by_year=acceleration_by_year,
            turning_points=turning_points,
            is_accelerating=is_accelerating,
            summary=summary_text,
            calculation_records=calculation_records,
            provenance=provenance_records
        )
