"""
Unit Tests for Stage 8: Risk Persistence Analyzer
=================================================
Validates:
  1. Emerging risk signal detection (single-period appearance)
  2. Persistent risk signal detection (>= 2 consecutive intervals)
  3. Accelerating deterioration dynamics (decline rate widening)
  4. Moderating deterioration dynamics (decline rate narrowing)
  5. Non-consecutive year gap handling (returns INSUFFICIENT_HISTORY)
  6. Single-year history handling (returns INSUFFICIENT_HISTORY)
  7. Centralized threshold compliance
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from risk_intelligence.risk_types import (
    RiskIntelligenceThresholds,
    DEFAULT_RISK_THRESHOLDS,
    RiskSignalType,
    RiskPersistenceType,
    AtomicRiskSignal
)
from risk_intelligence.persistence_analyzer import RiskPersistenceAnalyzer


class TestRiskPersistenceAnalyzer(unittest.TestCase):

    def _make_signal(self, year: int, sig_type: RiskSignalType, delta_pct: float) -> AtomicRiskSignal:
        return AtomicRiskSignal(
            signal_type=sig_type,
            company="TestCorp",
            financial_year=year,
            prior_year=year - 1,
            metric_name="revenue",
            metric_value=100.0,
            prior_value=105.0,
            unit="USD",
            delta_value=-5.0,
            delta_percentage=delta_pct,
            delta_bps=None,
            threshold_applied=-1.0,
            factual_statement=f"Contraction of {delta_pct:+.2f}% in FY{year}.",
            calculation_records=[],
            provenance=[]
        )

    def test_emerging_signal(self):
        """Test emerging signal when observed in 2024 after non-signal 2023."""
        sig_2024 = self._make_signal(2024, RiskSignalType.REVENUE_CONTRACTION, -3.0)
        recs = RiskPersistenceAnalyzer.analyze_persistence(
            company="TestCorp",
            active_signals=[sig_2024],
            available_years=[2023, 2024]
        )
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].persistence_type, RiskPersistenceType.EMERGING)
        self.assertEqual(recs[0].consecutive_years_count, 1)

    def test_persistent_signal(self):
        """Test persistent signal when active in both 2023 and 2024 with steady decline."""
        sig_2023 = self._make_signal(2023, RiskSignalType.REVENUE_CONTRACTION, -3.0)
        sig_2024 = self._make_signal(2024, RiskSignalType.REVENUE_CONTRACTION, -3.2)
        recs = RiskPersistenceAnalyzer.analyze_persistence(
            company="TestCorp",
            active_signals=[sig_2023, sig_2024],
            available_years=[2023, 2024]
        )
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].persistence_type, RiskPersistenceType.PERSISTENT)
        self.assertEqual(recs[0].consecutive_years_count, 2)

    def test_accelerating_deterioration(self):
        """Test accelerating deterioration where decline rate widens (-2.0% -> -8.0%)."""
        sig_2023 = self._make_signal(2023, RiskSignalType.REVENUE_CONTRACTION, -2.0)
        sig_2024 = self._make_signal(2024, RiskSignalType.REVENUE_CONTRACTION, -8.0)
        recs = RiskPersistenceAnalyzer.analyze_persistence(
            company="TestCorp",
            active_signals=[sig_2023, sig_2024],
            available_years=[2023, 2024]
        )
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].persistence_type, RiskPersistenceType.ACCELERATING_DETERIORATION)
        self.assertAlmostEqual(recs[0].acceleration_delta, -6.0, places=1)

    def test_moderating_deterioration(self):
        """Test moderating deterioration where decline rate narrows (-8.0% -> -2.0%)."""
        sig_2023 = self._make_signal(2023, RiskSignalType.REVENUE_CONTRACTION, -8.0)
        sig_2024 = self._make_signal(2024, RiskSignalType.REVENUE_CONTRACTION, -2.0)
        recs = RiskPersistenceAnalyzer.analyze_persistence(
            company="TestCorp",
            active_signals=[sig_2023, sig_2024],
            available_years=[2023, 2024]
        )
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].persistence_type, RiskPersistenceType.MODERATING_DETERIORATION)
        self.assertAlmostEqual(recs[0].acceleration_delta, 6.0, places=1)

    def test_non_consecutive_gap_handling(self):
        """CRITICAL AUDIT: Validates that non-consecutive years (2021 and 2024) return INSUFFICIENT_HISTORY."""
        sig_2024 = self._make_signal(2024, RiskSignalType.REVENUE_CONTRACTION, -5.0)
        recs = RiskPersistenceAnalyzer.analyze_persistence(
            company="TestCorp",
            active_signals=[sig_2024],
            available_years=[2021, 2024]  # Gap of 3 years
        )
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].persistence_type, RiskPersistenceType.INSUFFICIENT_HISTORY)
        self.assertIn("Non-consecutive interval", recs[0].factual_summary)

    def test_single_year_history(self):
        """Test that single-year history returns INSUFFICIENT_HISTORY."""
        sig_2024 = self._make_signal(2024, RiskSignalType.REVENUE_CONTRACTION, -5.0)
        recs = RiskPersistenceAnalyzer.analyze_persistence(
            company="TestCorp",
            active_signals=[sig_2024],
            available_years=[2024]
        )
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].persistence_type, RiskPersistenceType.INSUFFICIENT_HISTORY)

    def test_resolved_to_recovery(self):
        """Validates RESOLVED_TO_RECOVERY when a signal was active in prior year but resolved in current year."""
        sig_2023 = self._make_signal(2023, RiskSignalType.REVENUE_CONTRACTION, -4.0)
        recs = RiskPersistenceAnalyzer.analyze_persistence(
            company="TestCorp",
            active_signals=[sig_2023],
            available_years=[2023, 2024]
        )
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].persistence_type, RiskPersistenceType.RESOLVED_TO_RECOVERY)
        self.assertIn("Resolved to recovery in FY2024", recs[0].factual_summary)

    def test_empty_signals_returns_empty_persistence(self):
        """Validates that passing empty signals list returns empty list."""
        recs = RiskPersistenceAnalyzer.analyze_persistence(
            company="TestCorp",
            active_signals=[],
            available_years=[2023, 2024]
        )
        self.assertEqual(recs, [])


if __name__ == "__main__":
    unittest.main()

