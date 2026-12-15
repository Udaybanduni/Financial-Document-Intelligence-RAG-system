"""
Tests for Cross-Company Risk Incidence Benchmarker (Stage 8)
============================================================
Validates:
  - CrossCompanyRiskBenchmarker
  - RiskIncidenceComparison schema & serialization
  - Strict company isolation
  - Transparent reporting year coverage
  - Exact neutral ordering label: "ranking by observed risk-signal incidence within the evaluated cohort"
  - Neutral non-alarmist severity framing
  - Edge cases (differing calendars, missing years, negative earnings bases)
"""

import os
import sys
import unittest
from typing import Dict, Any

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from risk_intelligence.risk_types import (
    RiskIntelligenceThresholds,
    DEFAULT_RISK_THRESHOLDS,
    RiskSeverityTier,
    RiskIncidenceComparison,
    CompanyRiskProfile
)
from risk_intelligence.cross_company_risk import CrossCompanyRiskBenchmarker


class TestCrossCompanyRisk(unittest.TestCase):

    def setUp(self):
        # Company A: Healthy/Growing
        self.apple_metrics = {
            "revenue": {2021: 365817.0, 2022: 394328.0, 2023: 383285.0},
            "operating_income": {2021: 108949.0, 2022: 119437.0, 2023: 114301.0},
            "net_income": {2021: 94680.0, 2022: 99803.0, 2023: 96995.0},
            "operating_cash_flow": {2021: 104038.0, 2022: 122151.0, 2023: 110543.0},
            "operating_margin": {2021: 29.78, 2022: 30.29, 2023: 29.82}
        }

        # Company B: Moderate contraction in 2023
        self.msft_metrics = {
            "revenue": {2021: 168088.0, 2022: 198270.0, 2023: 211915.0},
            "operating_income": {2021: 69916.0, 2022: 83383.0, 2023: 88523.0},
            "net_income": {2021: 61271.0, 2022: 72738.0, 2023: 72361.0},
            "operating_cash_flow": {2021: 76740.0, 2022: 89035.0, 2023: 87582.0},
            "operating_margin": {2021: 41.59, 2022: 42.06, 2023: 41.77}
        }

        # Company C: Severe contraction across multiple statements in 2023
        self.distressed_metrics = {
            "revenue": {2021: 100000.0, 2022: 95000.0, 2023: 80000.0},
            "operating_income": {2021: 20000.0, 2022: 15000.0, 2023: 5000.0},
            "net_income": {2021: 15000.0, 2022: 10000.0, 2023: -2000.0},
            "operating_cash_flow": {2021: 18000.0, 2022: 12000.0, 2023: -1000.0},
            "operating_margin": {2021: 20.0, 2022: 15.79, 2023: 6.25}
        }

    def test_compare_cohort_risk_basic_structure(self):
        """Verifies full RiskIncidenceComparison assembly and mandatory fields."""
        cohort = {
            "Apple": self.apple_metrics,
            "Microsoft": self.msft_metrics
        }
        res = CrossCompanyRiskBenchmarker.compare_cohort_risk(
            company_metrics=cohort,
            cohort_name="Tech Peers"
        )
        self.assertIsInstance(res, RiskIncidenceComparison)
        self.assertEqual(res.cohort_name, "Tech Peers")
        self.assertEqual(set(res.company_profiles.keys()), {"Apple", "Microsoft"})
        self.assertEqual(
            res.ordering_description,
            "ranking by observed risk-signal incidence within the evaluated cohort"
        )
        self.assertEqual(len(res.cohort_incidence_matrix), 2)
        self.assertEqual(len(res.incidence_rankings), 2)

    def test_strict_company_isolation(self):
        """Verifies that signals detected in one peer do not pollute another peer's profile."""
        cohort = {
            "Apple": self.apple_metrics,
            "DistressedCo": self.distressed_metrics
        }
        res = CrossCompanyRiskBenchmarker.compare_cohort_risk(cohort)
        apple_prof = res.company_profiles["Apple"]
        distressed_prof = res.company_profiles["DistressedCo"]

        # DistressedCo has multiple contractions and negative net income
        self.assertTrue(len(distressed_prof.active_signals) > len(apple_prof.active_signals))
        # Ensure company labels inside signals are strictly isolated
        for sig in apple_prof.active_signals:
            self.assertEqual(sig.company, "Apple")
        for sig in distressed_prof.active_signals:
            self.assertEqual(sig.company, "DistressedCo")

    def test_coverage_transparency_missing_years(self):
        """Ensures companies with fewer years of disclosure are clearly identified and not treated as safer."""
        limited_co_metrics = {
            "revenue": {2023: 50000.0},
            "operating_income": {2023: 10000.0}
        }
        cohort = {
            "Apple": self.apple_metrics,
            "LimitedCo": limited_co_metrics
        }
        res = CrossCompanyRiskBenchmarker.compare_cohort_risk(cohort)
        lim_prof = res.company_profiles["LimitedCo"]
        self.assertEqual(lim_prof.reporting_years_coverage_count, 1)
        self.assertEqual(lim_prof.evaluated_years, [2023])

        # Matrix row transparently shows 1 year of coverage
        lim_row = next(r for r in res.cohort_incidence_matrix if r["company"] == "LimitedCo")
        self.assertEqual(lim_row["reporting_years_coverage_count"], 1)

    def test_ordering_by_observed_signal_incidence(self):
        """
        Tests ranking logic: higher severity tier and signal count should rank higher in observed incidence.
        """
        cohort = {
            "Apple": self.apple_metrics,
            "DistressedCo": self.distressed_metrics
        }
        res = CrossCompanyRiskBenchmarker.compare_cohort_risk(cohort)
        # DistressedCo has Tier 3 compound contraction, so it should rank first in risk incidence
        rankings = res.incidence_rankings
        # DistressedCo has higher severity tier (Tier 3 vs None/Tier 1)
        top_incidence_company = rankings[-1]["company"]  # sorted ascending by weight, DistressedCo is at end
        self.assertEqual(top_incidence_company, "DistressedCo")

    def test_differing_reporting_calendars_filtering(self):
        """Tests cohort comparison constrained to specific target years."""
        cohort = {
            "Apple": self.apple_metrics,
            "Microsoft": self.msft_metrics
        }
        res = CrossCompanyRiskBenchmarker.compare_cohort_risk(
            company_metrics=cohort,
            target_years=[2022, 2023]
        )
        self.assertEqual(res.comparison_years, [2022, 2023])
        self.assertEqual(res.company_profiles["Apple"].evaluated_years, [2022, 2023])
        self.assertEqual(res.company_profiles["Microsoft"].evaluated_years, [2022, 2023])

    def test_cumulative_metrics_calculation(self):
        """Verifies cumulative revenue growth % and margin change bps across evaluated years."""
        cohort = {"Apple": self.apple_metrics}
        res = CrossCompanyRiskBenchmarker.compare_cohort_risk(cohort)
        matrix = res.cohort_incidence_matrix
        apple_row = matrix[0]

        # 2021 Rev: 365817.0, 2023 Rev: 383285.0 -> growth: ((383285-365817)/365817) * 100 = 4.77%
        expected_cum_growth = round(((383285.0 - 365817.0) / 365817.0) * 100.0, 2)
        self.assertEqual(apple_row["cumulative_revenue_growth_pct"], expected_cum_growth)

        # 2021 Margin: 29.78%, 2023 Margin: 29.82% -> delta: (29.82 - 29.78) * 100 = 4.0 bps
        self.assertEqual(apple_row["cumulative_margin_change_bps"], 4.0)

    def test_cash_conversion_status_in_cohort(self):
        """Verifies cash conversion status is correctly classified in cross-company profiles."""
        cohort = {
            "Apple": self.apple_metrics,
            "DistressedCo": self.distressed_metrics
        }
        res = CrossCompanyRiskBenchmarker.compare_cohort_risk(cohort)
        apple_prof = res.company_profiles["Apple"]
        distressed_prof = res.company_profiles["DistressedCo"]

        self.assertEqual(apple_prof.cash_conversion_status, "valid_positive_earnings")
        # DistressedCo had net income of -2000 in 2023
        self.assertEqual(distressed_prof.cash_conversion_status, "undefined_negative_earnings_base")

    def test_empty_company_metrics_raises_value_error(self):
        """Verifies passing empty metrics dictionary raises ValueError."""
        with self.assertRaises(ValueError):
            CrossCompanyRiskBenchmarker.compare_cohort_risk(company_metrics={})

    def test_to_dict_serialization(self):
        """Verifies complete serialization of RiskIncidenceComparison."""
        cohort = {"Apple": self.apple_metrics}
        res = CrossCompanyRiskBenchmarker.compare_cohort_risk(cohort)
        d = res.to_dict()
        self.assertIsInstance(d, dict)
        self.assertEqual(d["cohort_name"], "Peer Group")
        self.assertIn("Apple", d["company_profiles"])
        self.assertIsInstance(d["cohort_incidence_matrix"], list)
        self.assertEqual(d["ordering_description"], "ranking by observed risk-signal incidence within the evaluated cohort")


if __name__ == "__main__":
    unittest.main()
