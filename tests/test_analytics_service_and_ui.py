"""
Unit and Integration Tests for Stage 10: Financial Analysis (Phase 3)
=====================================================================
Validates all 18 Phase 3 requirements against the real Stage 6 FinancialAnalyticsEngine:
  1. Successful Revenue YoY analysis
  2. Absolute change calculation
  3. Multi-year trend extraction
  4. Gross margin calculation
  5. Operating margin calculation
  6. Net margin calculation
  7. Compound Annual Growth Rate (CAGR) calculation
  8. Missing evidence safeguard handling
  9. Ambiguous evidence safeguard handling
 10. Zero-base growth calculation refusal
 11. Zero-revenue margin calculation refusal
 12. Non-positive CAGR calculation refusal
 13. Unit conversion and presentation alignment
 14. Incompatible / unresolved unit refusal
 15. 12-field Grounded Provenance matrix rendering
 16. Authoritative Calculation Record rendering
 17. Interactive Chart dataset generation
 18. Service error handling and graceful degradation
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd

# Add repo root and src/
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
for p in [_repo_root, _src_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from app.services.analytics_service import AnalyticsService, get_audited_reference_evidence
    from app.formatters.financial import FinancialFormatter
    from analytics.analytics_engine import FinancialAnalyticsEngine, FinancialAnalyticsResponse
    from analytics.calculator import CalculationRecord
except ImportError:
    from src.app.services.analytics_service import AnalyticsService, get_audited_reference_evidence
    from src.app.formatters.financial import FinancialFormatter
    from src.analytics.analytics_engine import FinancialAnalyticsEngine, FinancialAnalyticsResponse
    from src.analytics.calculator import CalculationRecord


class TestFinancialAnalyticsPhase3(unittest.TestCase):
    """Complete Stage 10 Phase 3 test suite using the real Stage 6 Analytics Engine."""

    @classmethod
    def setUpClass(cls):
        # Instantiate real Stage 6 engine and service
        cls.service = AnalyticsService()

    def test_1_successful_revenue_yoy_analysis(self):
        """Scenario 1: Verifies successful YoY growth analysis on Apple net sales."""
        res = self.service.analyze_parameters(
            company="Apple",
            metric="Revenue",
            analysis_type="YoY Growth",
            years=[2023, 2024]
        )
        self.assertEqual(res.get("status"), "success")
        self.assertEqual(res.get("intent"), "yoy_growth")
        calc_records = res.get("calculation_records", [])
        self.assertGreaterEqual(len(calc_records), 1)

        # Stage 6 returns YoY growth record
        yoy_rec = calc_records[0]
        self.assertEqual(yoy_rec.get("calculation_type"), "yoy_growth")
        self.assertIn("2024", yoy_rec.get("formula", ""))
        self.assertEqual(yoy_rec.get("operands", {}).get("FY_2024"), 383285.0)
        self.assertEqual(yoy_rec.get("operands", {}).get("FY_2023"), 394328.0)
        # (383285 - 394328) / 394328 * 100 = -2.80%
        self.assertAlmostEqual(yoy_rec.get("result_value"), -2.80, places=1)
        self.assertEqual(yoy_rec.get("result_unit"), "%")

    def test_2_absolute_change(self):
        """Scenario 2: Verifies absolute dollar change calculation on Apple revenue."""
        res = self.service.analyze_parameters(
            company="Apple",
            metric="Revenue",
            analysis_type="Absolute Change",
            years=[2023, 2024]
        )
        self.assertEqual(res.get("status"), "success")
        calc_records = res.get("calculation_records", [])
        self.assertGreaterEqual(len(calc_records), 1)
        # Find absolute change record
        abs_recs = [r for r in calc_records if r.get("calculation_type") == "absolute_change"]
        self.assertTrue(len(abs_recs) >= 1)
        abs_rec = abs_recs[0]
        # 383,285 - 394,328 = -11,043
        self.assertAlmostEqual(abs_rec.get("result_value"), -11043.0, places=1)

    def test_3_multi_year_trend(self):
        """Scenario 3: Verifies multi-year trend extraction across FY22, FY23, FY24."""
        res = self.service.analyze_parameters(
            company="Apple",
            metric="Revenue",
            analysis_type="Multi-Year Trend",
            years=[2022, 2023, 2024]
        )
        self.assertEqual(res.get("status"), "success")
        self.assertEqual(res.get("intent"), "multi_year_trend")
        extracted_vals = res.get("extracted_values", [])
        self.assertGreaterEqual(len(extracted_vals), 3)

        years_found = {v.get("financial_year") for v in extracted_vals}
        self.assertTrue({2022, 2023, 2024}.issubset(years_found))

    def test_4_gross_margin(self):
        """Scenario 4: Verifies gross margin calculation for Apple in FY2024."""
        res = self.service.analyze_parameters(
            company="Apple",
            metric="Gross Profit",
            analysis_type="Gross Margin",
            years=[2024]
        )
        self.assertEqual(res.get("status"), "success")
        self.assertEqual(res.get("intent"), "margin_analysis")
        calc_records = res.get("calculation_records", [])
        self.assertEqual(len(calc_records), 1)
        margin_rec = calc_records[0]
        # (172,933 / 383,285) * 100 = 45.12%
        self.assertAlmostEqual(margin_rec.get("result_value"), 45.12, places=1)
        self.assertEqual(margin_rec.get("result_unit"), "%")

    def test_5_operating_margin(self):
        """Scenario 5: Verifies operating margin calculation for Apple in FY2024."""
        res = self.service.analyze_parameters(
            company="Apple",
            metric="Operating Income",
            analysis_type="Operating Margin",
            years=[2024]
        )
        self.assertEqual(res.get("status"), "success")
        self.assertEqual(res.get("intent"), "margin_analysis")
        calc_records = res.get("calculation_records", [])
        self.assertEqual(len(calc_records), 1)
        margin_rec = calc_records[0]
        # (123,216 / 383,285) * 100 = 32.15%
        self.assertAlmostEqual(margin_rec.get("result_value"), 32.15, places=1)
        self.assertEqual(margin_rec.get("result_unit"), "%")

    def test_6_net_margin(self):
        """Scenario 6: Verifies net profit margin calculation for Apple in FY2024."""
        res = self.service.analyze_parameters(
            company="Apple",
            metric="Net Income",
            analysis_type="Net Margin",
            years=[2024]
        )
        self.assertEqual(res.get("status"), "success")
        self.assertEqual(res.get("intent"), "margin_analysis")
        calc_records = res.get("calculation_records", [])
        self.assertEqual(len(calc_records), 1)
        margin_rec = calc_records[0]
        # (93,736 / 383,285) * 100 = 24.46%
        self.assertAlmostEqual(margin_rec.get("result_value"), 24.46, places=1)
        self.assertEqual(margin_rec.get("result_unit"), "%")

    def test_7_cagr(self):
        """Scenario 7: Verifies CAGR calculation across multi-year period (FY22 to FY24)."""
        res = self.service.analyze_parameters(
            company="Apple",
            metric="Revenue",
            analysis_type="CAGR",
            years=[2022, 2024]
        )
        self.assertEqual(res.get("status"), "success")
        self.assertEqual(res.get("intent"), "cagr")
        calc_records = res.get("calculation_records", [])
        self.assertEqual(len(calc_records), 1)
        cagr_rec = calc_records[0]
        # ( (383,285 / 365,817) ** (1/2) - 1 ) * 100 = 2.36%
        self.assertAlmostEqual(cagr_rec.get("result_value"), 2.36, places=1)
        self.assertEqual(cagr_rec.get("result_unit"), "%")

    def test_8_missing_evidence(self):
        """Scenario 8: Verifies missing evidence safeguard for unverified historical years."""
        res = self.service.analyze_parameters(
            company="Apple",
            metric="Revenue",
            analysis_type="YoY Growth",
            years=[2011, 2012]
        )
        self.assertEqual(res.get("status"), "missing")
        self.assertIsNotNone(res.get("missing_evidence_state"))
        self.assertTrue("not found" in res.get("narrative_summary", "").lower() or "missing" in res.get("narrative_summary", "").lower())

    def test_9_ambiguous_evidence(self):
        """Scenario 9: Verifies ambiguous extraction safeguard when conflicting candidates exist."""
        res = self.service.analyze_parameters(
            company="Apple (Ambiguous Evidence Demo)",
            metric="Revenue",
            analysis_type="YoY Growth",
            years=[2023, 2024]
        )
        self.assertEqual(res.get("status"), "ambiguous")
        self.assertIsNotNone(res.get("ambiguous_extraction_state"))
        self.assertIn("ambiguous", res.get("narrative_summary", "").lower())

    def test_10_zero_base_refusal(self):
        """Scenario 10: Verifies division-by-zero safeguard refusal for zero-base growth."""
        res = self.service.analyze_parameters(
            company="Apple (Zero-Base Demo)",
            metric="Revenue",
            analysis_type="YoY Growth",
            years=[2023, 2024]
        )
        self.assertEqual(res.get("status"), "error")
        self.assertIn("zero", res.get("narrative_summary", "").lower())

    def test_11_zero_revenue_margin_refusal(self):
        """Scenario 11: Verifies near-zero revenue guard on margin calculation."""
        res = self.service.analyze_parameters(
            company="Apple (Zero-Revenue Margin Demo)",
            metric="Operating Income",
            analysis_type="Operating Margin",
            years=[2024]
        )
        self.assertEqual(res.get("status"), "error")
        self.assertIn("revenue is zero", res.get("narrative_summary", "").lower())

    def test_12_non_positive_cagr_refusal(self):
        """Scenario 12: Verifies non-positive base refusal for CAGR calculations."""
        res = self.service.analyze_parameters(
            company="Apple (Non-Positive CAGR Demo)",
            metric="Revenue",
            analysis_type="CAGR",
            years=[2022, 2024]
        )
        self.assertEqual(res.get("status"), "error")
        self.assertIn("non-positive", res.get("narrative_summary", "").lower())

    def test_13_unit_conversion_alignment(self):
        """Scenario 13: Verifies presentation unit formatting helpers without arithmetic alteration."""
        # 1. Currency formatting
        self.assertEqual(FinancialFormatter.format_currency(383285.0, "USD million"), "$383,285.0 M")
        self.assertEqual(FinancialFormatter.format_currency(1500000.0, "USD million"), "$1.50 T")
        # 2. Percentage formatting
        self.assertEqual(FinancialFormatter.format_percentage(2.02, include_sign=True), "+2.02%")
        self.assertEqual(FinancialFormatter.format_percentage(-2.80, include_sign=True), "-2.80%")
        # 3. Unit-specific formatting
        self.assertEqual(FinancialFormatter.format_value_with_unit(6.08, "usd_per_share"), "$6.08 per share")
        self.assertEqual(FinancialFormatter.format_value_with_unit(123216.0, "million", include_sign=False), "$123,216.00 M")

    def test_14_incompatible_unit_refusal(self):
        """Scenario 14: Verifies refusal when units cannot be resolved across periods."""
        res = self.service.analyze_parameters(
            company="Apple (Unresolved Unit Demo)",
            metric="Revenue",
            analysis_type="YoY Growth",
            years=[2023, 2024]
        )
        self.assertEqual(res.get("status"), "error")
        self.assertIn("unresolved unit", res.get("narrative_summary", "").lower())

    def test_15_provenance_rendering(self):
        """Scenario 15: Verifies complete 12-field Grounded Provenance matrix generation."""
        res = self.service.analyze_parameters(
            company="Apple",
            metric="Revenue",
            analysis_type="YoY Growth",
            years=[2023, 2024]
        )
        extracted = res.get("extracted_values", [])
        self.assertGreaterEqual(len(extracted), 1)

        df_prov = FinancialFormatter.format_provenance_table(extracted)
        self.assertIsInstance(df_prov, pd.DataFrame)
        expected_fields = [
            "Company", "Financial Year", "Document Year", "Metric", "Raw Token",
            "Raw Value", "Unit", "Normalized (USD)", "Source File", "Page",
            "Chunk ID", "Section"
        ]
        for field in expected_fields:
            self.assertIn(field, df_prov.columns)

    def test_16_calculation_record_rendering(self):
        """Scenario 16: Verifies calculation record presentation mapping."""
        res = self.service.analyze_parameters(
            company="Apple",
            metric="Revenue",
            analysis_type="YoY Growth",
            years=[2023, 2024]
        )
        records = res.get("calculation_records", [])
        self.assertGreaterEqual(len(records), 1)

        formatted = FinancialFormatter.format_calculation_record(records[0])
        self.assertIn("formula", formatted)
        self.assertIn("formatted_result", formatted)
        self.assertIn("explanation", formatted)
        self.assertIn("operands", formatted)
        self.assertEqual(formatted["unit"], "%")

    def test_17_chart_data_generation(self):
        """Scenario 17: Verifies clean chart-ready series DataFrame generation."""
        res = self.service.analyze_parameters(
            company="Apple",
            metric="Revenue",
            analysis_type="Multi-Year Trend",
            years=[2022, 2023, 2024]
        )
        extracted = res.get("extracted_values", [])
        chart_df = FinancialFormatter.format_chart_data(extracted)
        self.assertIsInstance(chart_df, pd.DataFrame)
        self.assertFalse(chart_df.empty)
        self.assertEqual(chart_df.index.name, "Financial Year")
        self.assertGreaterEqual(len(chart_df), 3)

    def test_18_error_handling(self):
        """Scenario 18: Verifies service boundary error resilience on invalid input or exceptions."""
        # 1. Invalid empty parameters
        res_empty = self.service.analyze(query_text=None, company=None)
        self.assertEqual(res_empty.get("status"), "error")
        self.assertIn("Please select", res_empty.get("narrative_summary", ""))

        # 2. Engine exception resilience
        mock_broken_engine = MagicMock()
        mock_broken_engine.analyze.side_effect = RuntimeError("Simulated calculation crash")
        broken_service = AnalyticsService(analytics_engine=mock_broken_engine)
        res_crash = broken_service.analyze(query_text="What was Apple revenue?")
        self.assertEqual(res_crash.get("status"), "error")
        self.assertIn("Simulated calculation crash", res_crash.get("narrative_summary", ""))


if __name__ == "__main__":
    unittest.main()
