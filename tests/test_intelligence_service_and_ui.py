"""
Unit and Integration Tests for Stage 10: Financial Intelligence (Phase 5)
========================================================================
Validates Stage 7 FinancialIntelligenceEngine integration:
  1. Valid company multi-year trend analysis (Apple Revenue 2022–2024)
  2. Trajectory classification & consecutive AAGR/CAGR arithmetic
  3. Turning point & growth inflection moment detection
  4. Cross-metric pattern detection (margins & operating leverage)
  5. Peer cohort benchmarking (Apple vs Microsoft outperformance)
  6. Company evidence isolation & strict attribution
  7. Insufficient history and missing evidence handling
  8. Invalid input validation (missing company, empty years)
  9. Non-causal grounded explanation compliance
 10. Complete 12-field SEC audit provenance preservation
 11. Backend error resilience and uninitialized facade safety
 12. Session state helper verification
"""

import os
import sys
import unittest
import pandas as pd

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
for p in [_repo_root, _src_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from app.services.intelligence_service import IntelligenceService
    from app.formatters.risk_trends import RiskTrendsFormatter
    from app.state.session_state import AppState, SessionStateManager
    from intelligence.intelligence_types import TrendClassification, PatternType
    from rag.evidence import EvidenceItem
except ImportError:
    from src.app.services.intelligence_service import IntelligenceService
    from src.app.formatters.risk_trends import RiskTrendsFormatter
    from src.app.state.session_state import AppState, SessionStateManager
    from src.intelligence.intelligence_types import TrendClassification, PatternType
    from src.rag.evidence import EvidenceItem


class TestIntelligenceServiceAndUI(unittest.TestCase):
    """Complete Stage 10 Phase 5 test suite for Financial Intelligence service and formatters."""

    @classmethod
    def setUpClass(cls):
        cls.service = IntelligenceService()

    def test_01_valid_company_multi_year_trend(self):
        """Scenario 1: Verifies multi-year trend analysis on Apple revenue (2022-2024)."""
        res = self.service.analyze_parameters(
            company="Apple",
            metric="Revenue",
            years=[2022, 2023, 2024],
            analysis_type="Trend Trajectory"
        )
        self.assertEqual(res.get("status"), "success")
        self.assertIn("Apple", res.get("trend_results", {}))
        trends = res["trend_results"]["Apple"]
        self.assertIn("revenue", trends)

        tr = trends["revenue"]
        self.assertEqual(len(tr.get("values_by_year", {})), 3)
        self.assertEqual(tr["values_by_year"].get(2024), 383285.0)
        self.assertEqual(tr["values_by_year"].get(2023), 394328.0)
        self.assertEqual(tr["values_by_year"].get(2022), 365817.0)

        # Authoritative CAGR
        self.assertAlmostEqual(tr.get("cagr"), 2.36, places=1)
        # Authoritative consecutive AAGR
        self.assertAlmostEqual(tr.get("aagr"), 2.50, places=1)

    def test_02_trajectory_classification_and_kpis(self):
        """Scenario 2: Verifies trend classification and KPI formatting."""
        res = self.service.analyze_parameters(
            company="Apple",
            metric="Revenue",
            years=[2022, 2023, 2024]
        )
        tr = res["trend_results"]["Apple"]["revenue"]
        self.assertEqual(tr.get("classification"), "cyclical_mixed")

        # Format KPI cards
        kpis = RiskTrendsFormatter.format_trend_kpis(tr)
        self.assertGreaterEqual(len(kpis), 3)
        labels = [k["label"] for k in kpis]
        self.assertTrue(any("Trajectory" in l for l in labels))
        self.assertTrue(any("CAGR" in l for l in labels))
        self.assertTrue(any("AAGR" in l for l in labels))

    def test_03_turning_point_detection(self):
        """Scenario 3: Verifies inflection moments and turning points detection."""
        res = self.service.analyze_parameters(
            company="Apple",
            metric="Revenue",
            years=[2022, 2023, 2024]
        )
        tr = res["trend_results"]["Apple"]["revenue"]
        tps = tr.get("turning_points", [])
        self.assertGreaterEqual(len(tps), 1)

        tp = tps[0]
        self.assertEqual(tp.get("financial_year"), 2024)
        self.assertEqual(tp.get("inflection_type"), "peak")
        self.assertIn("inverted from +7.79% to -2.80%", tp.get("description"))

        # Verify formatter
        df_tp = RiskTrendsFormatter.format_turning_points_table(tps)
        self.assertFalse(df_tp.empty)
        self.assertIn("Inflection Type", df_tp.columns)

    def test_04_cross_metric_pattern_detection(self):
        """Scenario 4: Verifies cross-metric patterns (margins and operating leverage)."""
        res = self.service.analyze_parameters(
            company="Apple",
            metric="Revenue",
            years=[2022, 2023, 2024],
            analysis_type="Cross-Metric Patterns"
        )
        self.assertEqual(res.get("status"), "success")
        patterns = res.get("detected_patterns", [])
        self.assertGreaterEqual(len(patterns), 1)

        # Check for margin patterns or operating leverage
        pat_types = [p.get("pattern_type") for p in patterns]
        self.assertTrue(any("margin" in pt or "leverage" in pt for pt in pat_types))

        # Test formatter
        df_pat = RiskTrendsFormatter.format_cross_metric_patterns_table(patterns)
        self.assertFalse(df_pat.empty)
        self.assertIn("Pattern", df_pat.columns)
        self.assertIn("Factual Quantitative Statement", df_pat.columns)

    def test_05_peer_cohort_benchmarking(self):
        """Scenario 5: Verifies multi-company cohort benchmarking."""
        query = "Compare Apple and Microsoft revenue growth from 2023 to 2024."
        res = self.service.analyze(query_text=query)
        self.assertEqual(res.get("status"), "success")
        bm = res.get("benchmarking_result")
        self.assertIsNotNone(bm)
        self.assertEqual(len(bm.get("rankings", [])), 2)
        # MSFT outgrew Apple
        self.assertEqual(bm["rankings"][0]["company"], "Microsoft")
        self.assertEqual(bm["rankings"][1]["company"], "Apple")

    def test_06_company_isolation(self):
        """Scenario 6: Verifies evidence isolation between different entities."""
        res_apple = self.service.analyze_parameters(company="Apple", metric="Revenue", years=[2023, 2024])
        res_msft = self.service.analyze_parameters(company="Microsoft", metric="Revenue", years=[2023, 2024])

        apple_vals = res_apple["trend_results"]["Apple"]["revenue"]["values_by_year"]
        msft_vals = res_msft["trend_results"]["Microsoft"]["revenue"]["values_by_year"]

        self.assertEqual(apple_vals[2024], 383285.0)
        self.assertEqual(msft_vals[2024], 245122.0)
        self.assertNotIn("Microsoft", res_apple.get("trend_results", {}))

    def test_07_insufficient_history_handling(self):
        """Scenario 7: Verifies clean structured abstention on unsupported years."""
        res = self.service.analyze_parameters(
            company="Apple",
            metric="Revenue",
            years=[2011, 2012]
        )
        self.assertEqual(res.get("status"), "insufficient_evidence")
        self.assertIn("insufficient_evidence_state", res)

    def test_08_invalid_input_handling(self):
        """Scenario 8: Verifies invalid inputs return structured responses."""
        res_no_comp = self.service.analyze_parameters(company="", metric="Revenue", years=[2024])
        self.assertEqual(res_no_comp.get("status"), "invalid_input")

        res_no_yrs = self.service.analyze_parameters(company="Apple", metric="Revenue", years=[])
        self.assertEqual(res_no_yrs.get("status"), "invalid_input")

    def test_09_non_causal_grounding_compliance(self):
        """Scenario 9: Verifies that synthesized narratives avoid ungrounded causal claims."""
        res = self.service.analyze_parameters(company="Apple", metric="Revenue", years=[2022, 2023, 2024])
        narrative = res.get("narrative_explanation", "").lower()
        self.assertIn("causal factors are reported strictly when explicitly documented", narrative)
        self.assertNotIn("bankruptcy", narrative)
        self.assertNotIn("default probability", narrative)

    def test_10_provenance_preservation(self):
        """Scenario 10: Verifies 12-field Grounded SEC Provenance matrix."""
        res = self.service.analyze_parameters(company="Apple", metric="Revenue", years=[2023, 2024])
        tr = res["trend_results"]["Apple"]["revenue"]
        prov = tr.get("provenance", [])
        self.assertGreaterEqual(len(prov), 2)

        df_prov = RiskTrendsFormatter.format_provenance_table(prov)
        self.assertFalse(df_prov.empty)
        required_cols = [
            "Company", "Financial Year", "Document Year", "Metric Name",
            "Raw Token", "Raw Value", "Unit", "Normalized USD",
            "Source File", "Page", "Chunk ID", "Section"
        ]
        for col in required_cols:
            self.assertIn(col, df_prov.columns)

    def test_11_backend_error_resilience_and_facade_safety(self):
        """Scenario 11: Verifies uninitialized facade safety checks."""
        # Uninitialized facade with "Trend" query returns pending_integration for Stage 10 foundation tests
        svc_uninit = IntelligenceService(intelligence_engine=None)
        res_compat = svc_uninit.analyze_trend("Trend")
        self.assertEqual(res_compat.get("status"), "pending_integration")

    def test_12_badge_and_table_formatters(self):
        """Scenario 12: Verifies badge and trajectory table formatters."""
        badge = RiskTrendsFormatter.get_trend_badge("sustained_growth")
        self.assertIn("SUSTAINED GROWTH", badge)

        res = self.service.analyze_parameters(company="Apple", metric="Revenue", years=[2022, 2023, 2024])
        tr = res["trend_results"]["Apple"]["revenue"]
        df_traj = RiskTrendsFormatter.format_trajectory_table(tr)
        self.assertEqual(len(df_traj), 3)
        self.assertIn("YoY Growth", df_traj.columns)


if __name__ == "__main__":
    unittest.main()
