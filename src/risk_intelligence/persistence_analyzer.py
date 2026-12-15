"""
Deterministic Risk Persistence Analyzer (Stage 8)
==================================================
Tracks financial risk signals across consecutive multi-year reporting periods:
  - Emerging risk signals (first observed in current year)
  - Persistent risk signals (active across >= 2 consecutive years)
  - Accelerating deterioration (rate of contraction expanding)
  - Moderating deterioration (rate of contraction narrowing)
  - Resolved signals (cleared into positive growth or recovery)
  - Insufficient history (non-consecutive gaps or single-year history)

Guarantees:
  - Consecutive interval rule: Non-consecutive years are never treated as annual steps.
  - Centralized thresholds: Derived strictly from RiskIntelligenceThresholds.
  - Pure Python determinism: Factual tracking of signal continuity and momentum.
"""

from typing import List, Dict, Optional, Tuple, Any

try:
    from risk_intelligence.risk_types import (
        RiskIntelligenceThresholds,
        DEFAULT_RISK_THRESHOLDS,
        RiskSignalType,
        RiskPersistenceType,
        AtomicRiskSignal,
        RiskPersistenceRecord
    )
except ImportError:
    from src.risk_intelligence.risk_types import (
        RiskIntelligenceThresholds,
        DEFAULT_RISK_THRESHOLDS,
        RiskSignalType,
        RiskPersistenceType,
        AtomicRiskSignal,
        RiskPersistenceRecord
    )


class RiskPersistenceAnalyzer:
    """
    Deterministic analyzer of risk signal persistence, acceleration, and resolution.
    """

    @classmethod
    def analyze_persistence(
        cls,
        company: str,
        active_signals: List[AtomicRiskSignal],
        available_years: List[int],
        thresholds: Optional[RiskIntelligenceThresholds] = None
    ) -> List[RiskPersistenceRecord]:
        """
        Analyzes the temporal persistence of detected atomic risk signals.
        """
        if thresholds is None:
            thresholds = DEFAULT_RISK_THRESHOLDS

        if not available_years or len(available_years) < 2:
            # Insufficient history for persistence
            records: List[RiskPersistenceRecord] = []
            for s in active_signals:
                records.append(RiskPersistenceRecord(
                    signal_type=s.signal_type,
                    company=company,
                    evaluated_years=available_years,
                    persistence_type=RiskPersistenceType.INSUFFICIENT_HISTORY,
                    consecutive_years_count=1,
                    annual_deltas={s.financial_year: s.delta_percentage or s.delta_bps or s.delta_value or 0.0},
                    acceleration_delta=None,
                    factual_summary=f"Insufficient historical intervals to evaluate multi-year persistence for {s.signal_type.value}."
                ))
            return records

        sorted_years = sorted(available_years)

        # Group signals by (signal_type, financial_year)
        signals_by_type_year: Dict[RiskSignalType, Dict[int, AtomicRiskSignal]] = {}
        for s in active_signals:
            if s.signal_type not in signals_by_type_year:
                signals_by_type_year[s.signal_type] = {}
            signals_by_type_year[s.signal_type][s.financial_year] = s

        persistence_records: List[RiskPersistenceRecord] = []

        # Evaluate each signal type across consecutive year intervals
        for sig_type, year_map in signals_by_type_year.items():
            active_yrs = sorted(year_map.keys())
            latest_active_yr = active_yrs[-1]

            # Check if signal was active in prior year but resolved in subsequent year
            if latest_active_yr < sorted_years[-1]:
                idx_active = sorted_years.index(latest_active_yr)
                succ_yr = sorted_years[idx_active + 1]
                if succ_yr - latest_active_yr == 1:
                    persistence_records.append(RiskPersistenceRecord(
                        signal_type=sig_type,
                        company=company,
                        evaluated_years=[latest_active_yr, succ_yr],
                        persistence_type=RiskPersistenceType.RESOLVED_TO_RECOVERY,
                        consecutive_years_count=1,
                        annual_deltas={latest_active_yr: cls._extract_delta(year_map[latest_active_yr])},
                        acceleration_delta=None,
                        factual_summary=(
                            f"Resolved to recovery in FY{succ_yr}: {sig_type.value} was active in FY{latest_active_yr} "
                            f"but was not triggered in FY{succ_yr}."
                        )
                    ))
                    continue

            # Check if there is a consecutive predecessor
            idx_in_all = sorted_years.index(latest_active_yr) if latest_active_yr in sorted_years else -1
            if idx_in_all <= 0:
                # First year in history, or missing predecessor
                persistence_records.append(RiskPersistenceRecord(
                    signal_type=sig_type,
                    company=company,
                    evaluated_years=[latest_active_yr],
                    persistence_type=RiskPersistenceType.EMERGING,
                    consecutive_years_count=1,
                    annual_deltas={latest_active_yr: cls._extract_delta(year_map[latest_active_yr])},
                    acceleration_delta=None,
                    factual_summary=f"Emerging signal in FY{latest_active_yr}: {sig_type.value} observed without prior-year signal."
                ))
                continue

            prior_year = sorted_years[idx_in_all - 1]
            is_consecutive = (latest_active_yr - prior_year == 1)

            if not is_consecutive:
                persistence_records.append(RiskPersistenceRecord(
                    signal_type=sig_type,
                    company=company,
                    evaluated_years=[prior_year, latest_active_yr],
                    persistence_type=RiskPersistenceType.INSUFFICIENT_HISTORY,
                    consecutive_years_count=1,
                    annual_deltas={latest_active_yr: cls._extract_delta(year_map[latest_active_yr])},
                    acceleration_delta=None,
                    factual_summary=(
                        f"Non-consecutive interval between {prior_year} and {latest_active_yr}; "
                        f"persistence classification suppressed."
                    )
                ))
                continue

            # Check if active in prior year
            if prior_year in year_map:
                # Active in both consecutive years -> PERSISTENT, ACCELERATING, or MODERATING
                delta_p = cls._extract_delta(year_map[prior_year])
                delta_c = cls._extract_delta(year_map[latest_active_yr])

                # Momentum / acceleration:
                # For negative percentages (e.g. -2.0% -> -8.0%), deterioration accelerated (diff = -6.0 pp)
                accel_diff = round(delta_c - delta_p, 2)

                if delta_c < delta_p - thresholds.acceleration_epsilon:
                    p_type = RiskPersistenceType.ACCELERATING_DETERIORATION
                    summary_text = (
                        f"Accelerating deterioration in FY{latest_active_yr}: {sig_type.value} rate widened "
                        f"from {delta_p:+.2f} in FY{prior_year} to {delta_c:+.2f} in FY{latest_active_yr} (delta = {accel_diff:+.2f})."
                    )
                elif delta_c > delta_p + thresholds.acceleration_epsilon:
                    p_type = RiskPersistenceType.MODERATING_DETERIORATION
                    summary_text = (
                        f"Moderating deterioration in FY{latest_active_yr}: {sig_type.value} rate narrowed "
                        f"from {delta_p:+.2f} in FY{prior_year} to {delta_c:+.2f} in FY{latest_active_yr} (delta = {accel_diff:+.2f})."
                    )
                else:
                    p_type = RiskPersistenceType.PERSISTENT
                    summary_text = (
                        f"Persistent signal across FY{prior_year}-FY{latest_active_yr}: {sig_type.value} active "
                        f"for 2 consecutive fiscal periods ({delta_p:+.2f} -> {delta_c:+.2f})."
                    )

                persistence_records.append(RiskPersistenceRecord(
                    signal_type=sig_type,
                    company=company,
                    evaluated_years=[prior_year, latest_active_yr],
                    persistence_type=p_type,
                    consecutive_years_count=2,
                    annual_deltas={prior_year: delta_p, latest_active_yr: delta_c},
                    acceleration_delta=accel_diff,
                    factual_summary=summary_text
                ))
            else:
                # Inactive in prior year, active in current consecutive year -> EMERGING
                delta_c = cls._extract_delta(year_map[latest_active_yr])
                persistence_records.append(RiskPersistenceRecord(
                    signal_type=sig_type,
                    company=company,
                    evaluated_years=[prior_year, latest_active_yr],
                    persistence_type=RiskPersistenceType.EMERGING,
                    consecutive_years_count=1,
                    annual_deltas={latest_active_yr: delta_c},
                    acceleration_delta=None,
                    factual_summary=(
                        f"Emerging signal in FY{latest_active_yr}: {sig_type.value} observed following "
                        f"non-signal performance in FY{prior_year} ({delta_c:+.2f})."
                    )
                ))

        return persistence_records

    @staticmethod
    def _extract_delta(signal: AtomicRiskSignal) -> float:
        """Extracts the primary numerical delta for momentum comparisons."""
        if signal.delta_percentage is not None:
            return signal.delta_percentage
        if signal.delta_bps is not None:
            return signal.delta_bps
        if signal.delta_value is not None:
            return signal.delta_value
        return signal.metric_value
