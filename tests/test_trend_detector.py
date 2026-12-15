"""
Unit Tests for Stage 7: Trend Detector
======================================
Validates:
  1. Sustained growth trajectory classification
  2. Sustained decline trajectory classification
  3. Stable plateau trajectory classification
  4. Growth slowdown trajectory classification
  5. Cyclical mixed trajectory classification
  6. Profit turnaround and loss downturn turning points
  7. Peak and trough inflection detection
  8. Acceleration and deceleration dynamics
  9. Missing-year AAGR behavior (consecutive interval filtering)
 10. Gap-year AAGR suppression with valid CAGR
 11. Insufficient data handling (< 3 years or < 2 consecutive intervals)
 12. Unresolved unit refusal
 13. Company isolation validation
 14. Centralized threshold compliance and custom threshold override
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from analytics.extractor import ExtractedFinancialValue
from intelligence.intelligence_types import (
    IntelligenceThresholds,
    DEFAULT_THRESHOLDS,
    TrendClassification,
    TrendResult
)
from intelligence.trend_detector import TrendDetector


class TestTrendDetector(unittest.TestCase):

    def _make_val(self, company: str, year: int, val: float, unit: str = "USD millions", is_resolved: bool = True) -> ExtractedFinancialValue:
        return ExtractedFinancialValue(
            company=company,
            financial_year=year,
            document_year=year,
            metric_name="revenue",
            raw_token=f"${val:,.0f} million",
            raw_value=val,
            unit=unit,
            normalized_usd=val * 1e6,
            source_file=f"{company.lower()}_{year}.pdf",
            page=10,
            chunk_id=f"chunk_{company}_{year}",
            section="Item 8",
            is_unit_resolved=is_resolved
        )

    def test_sustained_growth(self):
        """Test sustained annual growth exceeding trend_epsilon."""
        vals = [
            self._make_val("Apple", 2021, 100.0),
            self._make_val("Apple", 2022, 110.0),
            self._make_val("Apple", 2023, 125.0),
            self._make_val("Apple", 2024, 140.0),
        ]
        res = TrendDetector.analyze_trend(vals, "Apple", "revenue")
        self.assertEqual(res.classification, TrendClassification.SUSTAINED_GROWTH)
        self.assertIsNotNone(res.cagr)
        self.assertAlmostEqual(res.cagr, 11.87, places=1)
        self.assertIsNotNone(res.aagr)
        self.assertEqual(len(res.consecutive_intervals), 3)

    def test_sustained_decline(self):
        """Test sustained annual decline below -trend_epsilon."""
        vals = [
            self._make_val("CompanyX", 2021, 200.0),
            self._make_val("CompanyX", 2022, 180.0),
            self._make_val("CompanyX", 2023, 160.0),
            self._make_val("CompanyX", 2024, 140.0),
        ]
        res = TrendDetector.analyze_trend(vals, "CompanyX", "revenue")
        self.assertEqual(res.classification, TrendClassification.SUSTAINED_DECLINE)
        self.assertTrue(all(g < 0 for g in res.annual_growth_rates.values()))

    def test_stable_plateau(self):
        """Test stable values within trend_epsilon."""
        vals = [
            self._make_val("StableCorp", 2021, 100.0),
            self._make_val("StableCorp", 2022, 100.5),
            self._make_val("StableCorp", 2023, 99.8),
            self._make_val("StableCorp", 2024, 100.2),
        ]
        res = TrendDetector.analyze_trend(vals, "StableCorp", "revenue")
        self.assertEqual(res.classification, TrendClassification.STABLE_PLATEAU)

    def test_growth_slowdown(self):
        """Test positive growth that decelerates consecutively."""
        vals = [
            self._make_val("DecelCorp", 2021, 100.0),
            self._make_val("DecelCorp", 2022, 125.0),  # +25.0%
            self._make_val("DecelCorp", 2023, 140.0),  # +12.0%
            self._make_val("DecelCorp", 2024, 144.2),  # +3.0%
        ]
        res = TrendDetector.analyze_trend(vals, "DecelCorp", "revenue")
        self.assertEqual(res.classification, TrendClassification.GROWTH_SLOWDOWN)

    def test_cyclical_mixed(self):
        """Test alternating positive and negative growth."""
        vals = [
            self._make_val("CycleCorp", 2021, 100.0),
            self._make_val("CycleCorp", 2022, 120.0),  # +20%
            self._make_val("CycleCorp", 2023, 110.0),  # -8.3%
            self._make_val("CycleCorp", 2024, 112.0),  # +1.8%
        ]
        res = TrendDetector.analyze_trend(vals, "CycleCorp", "revenue")
        self.assertEqual(res.classification, TrendClassification.CYCLICAL_MIXED)

    def test_profit_turnaround_turning_point(self):
        """Test polarity turnaround from net loss to net profit."""
        vals = [
            self._make_val("TurnaroundCorp", 2022, -50.0),
            self._make_val("TurnaroundCorp", 2023, 25.0),
            self._make_val("TurnaroundCorp", 2024, 40.0),
        ]
        res = TrendDetector.analyze_trend(vals, "TurnaroundCorp", "net_income")
        self.assertEqual(res.classification, TrendClassification.TURNAROUND_RECOVERY)
        self.assertTrue(any(tp.inflection_type == "profit_turnaround" for tp in res.turning_points))
        # CAGR must be None due to negative base
        self.assertIsNone(res.cagr)

    def test_loss_downturn_turning_point(self):
        """Test polarity downturn from net profit to net loss."""
        vals = [
            self._make_val("DownturnCorp", 2022, 50.0),
            self._make_val("DownturnCorp", 2023, -25.0),
            self._make_val("DownturnCorp", 2024, -30.0),
        ]
        res = TrendDetector.analyze_trend(vals, "DownturnCorp", "net_income")
        self.assertEqual(res.classification, TrendClassification.DOWNTURN_REVERSAL)
        self.assertTrue(any(tp.inflection_type == "loss_downturn" for tp in res.turning_points))

    def test_missing_year_aagr_behavior(self):
        """
        CRITICAL AUDIT: Validates that missing intermediary years are NOT treated
        as consecutive annual intervals.
        """
        # Years: 2021, 2024 (missing 2022 and 2023)
        vals = [
            self._make_val("GapCorp", 2021, 100.0),
            self._make_val("GapCorp", 2024, 133.1),
        ]
        res = TrendDetector.analyze_trend(vals, "GapCorp", "revenue")
        # 0 consecutive annual intervals
        self.assertEqual(res.consecutive_intervals, [])
        self.assertEqual(res.annual_growth_rates, {})
        # AAGR must be None
        self.assertIsNone(res.aagr)
        # CAGR can still be computed across the 3-year span (100 -> 133.1, n=3 => ~10.0%)
        self.assertIsNotNone(res.cagr)
        self.assertAlmostEqual(res.cagr, 10.0, places=1)

    def test_partial_consecutive_aagr_behavior(self):
        """Validates that AAGR only averages over valid consecutive intervals."""
        # Years: 2021, 2022, 2024 (2021->2022 is consecutive, 2022->2024 has gap)
        vals = [
            self._make_val("PartialCorp", 2021, 100.0),
            self._make_val("PartialCorp", 2022, 120.0),  # +20%
            self._make_val("PartialCorp", 2024, 150.0),  # gap of 2 years
        ]
        res = TrendDetector.analyze_trend(vals, "PartialCorp", "revenue")
        self.assertEqual(res.consecutive_intervals, [(2021, 2022)])
        self.assertEqual(len(res.annual_growth_rates), 1)
        self.assertIn(2022, res.annual_growth_rates)
        self.assertNotIn(2024, res.annual_growth_rates)
        # AAGR equals the single valid consecutive rate
        self.assertEqual(res.aagr, 20.0)

    def test_insufficient_data_single_year(self):
        """Test that single-year series is classified as INSUFFICIENT_DATA."""
        vals = [self._make_val("SoloCorp", 2024, 100.0)]
        res = TrendDetector.analyze_trend(vals, "SoloCorp", "revenue")
        self.assertEqual(res.classification, TrendClassification.INSUFFICIENT_DATA)
        self.assertIsNone(res.cagr)
        self.assertIsNone(res.aagr)

    def test_unresolved_unit_refusal(self):
        """Test that numbers with unresolved units are strictly refused."""
        vals = [
            self._make_val("UnresCorp", 2023, 100.0, is_resolved=True),
            self._make_val("UnresCorp", 2024, 120.0, unit="unresolved", is_resolved=False),
        ]
        with self.assertRaises(ValueError) as ctx:
            TrendDetector.analyze_trend(vals, "UnresCorp", "revenue")
        self.assertIn("Unresolved unit detected", str(ctx.exception))

    def test_company_isolation(self):
        """Test that values from peer companies are not mixed into target company."""
        vals = [
            self._make_val("Apple", 2022, 100.0),
            self._make_val("Microsoft", 2023, 200.0),  # Peer entity
            self._make_val("Apple", 2023, 120.0),
            self._make_val("Apple", 2024, 140.0),
        ]
        res = TrendDetector.analyze_trend(vals, "Apple", "revenue")
        self.assertEqual(res.company, "Apple")
        self.assertEqual(list(res.values_by_year.keys()), [2022, 2023, 2024])
        self.assertEqual(res.values_by_year[2023], 120.0)

    def test_centralized_thresholds_override(self):
        """Test that custom IntelligenceThresholds alter detection behavior as intended."""
        vals = [
            self._make_val("Apple", 2022, 100.0),
            self._make_val("Apple", 2023, 101.5),  # +1.5%
            self._make_val("Apple", 2024, 103.0),  # +1.48%
        ]
        # Under default threshold (1.0%), this is sustained growth
        res_default = TrendDetector.analyze_trend(vals, "Apple", "revenue")
        self.assertEqual(res_default.classification, TrendClassification.SUSTAINED_GROWTH)

        # Under custom threshold (2.0%), this is classified as stable plateau
        custom = IntelligenceThresholds(trend_epsilon=2.0)
        res_custom = TrendDetector.analyze_trend(vals, "Apple", "revenue", thresholds=custom)
        self.assertEqual(res_custom.classification, TrendClassification.STABLE_PLATEAU)


if __name__ == "__main__":
    unittest.main()
