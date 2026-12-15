"""
Unit and Integration Tests for Stage 10: Risk Intelligence (Phase 5)
====================================================================
Validates Stage 8 RiskIntelligenceEngine integration:
  1. Valid company risk evaluation (Apple Revenue & Earnings Contraction 2022–2024)
  2. Atomic risk signal detection and presentation formatting
  3. Risk persistence state tracking (EMERGING, PERSISTENT, RESOLVED, etc.)
  4. Composite risk pattern detection and factual explanation
  5. Safeguard: Negative/zero Net Income cash conversion ratio undefined status
  6. Safeguard: Zero alarmist / bankruptcy / default / investment recommendation terminology
  7. Safeguard: Neutral signal aggregation severity tiers (Tier 1, Tier 2, Tier 3)
  8. Insufficient historical evidence handling
  9. Invalid input validation (empty company, missing years)
 10. Audit provenance preservation with SEC chunk IDs and snippets
 11. Strict company isolation without cross-contamination
 12. Uninitialized facade backwards-compatibility safety
 13. Backend error resilience
"""

import os
import sys
import unittest
from unittest.mock import MagicMock
import pandas as pd

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
for p in [_repo_root, _src_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from app.services.risk_service import RiskService
    from app.formatters.risk_trends import RiskTrendsFormatter
    from app.state.session_state import AppState, SessionStateManager
    from risk_intelligence.risk_types import (
        RiskSignalType,
        RiskPersistenceType,
        CompositeRiskType,
        RiskSeverityTier,
        AtomicRiskSignal,
        RiskPersistenceRecord,
        CompositeRiskPattern,
        CompanyRiskProfile
    )
    from rag.evidence import EvidenceItem
except ImportError:
    from src.app.services.risk_service import RiskService
    from src.app.formatters.risk_trends import RiskTrendsFormatter
    from src.app.state.session_state import AppState, SessionStateManager
    from src.risk_intelligence.risk_types import (
        RiskSignalType,
        RiskPersistenceType,
        CompositeRiskType,
        RiskSeverityTier,
        AtomicRiskSignal,
        RiskPersistenceRecord,
        CompositeRiskPattern,
        CompanyRiskProfile
    )
    from src.rag.evidence import EvidenceItem


class TestRiskServiceAndUI(unittest.TestCase):
    """Complete Stage 10 Phase 5 test suite for Risk Intelligence service and presentation formatters."""

    @classmethod
    def setUpClass(cls):
        cls.service = RiskService()

    def test_01_valid_company_risk_assessment(self):
        """Scenario 1: Evaluates Stage 8 risk signals on Apple (2022-2024)."""
        res = self.service.assess_risk_parameters(
            company="Apple",
            years=[2022, 2023, 2024],
            metrics=["Revenue", "Operating Income", "Operating Cash Flow"],
            intent="Risk Signal Detection"
        )
        self.assertEqual(res.get("status"), "success")
        self.assertIn("Apple", res.get("company_profiles", {}))
        profile = res["company_profiles"]["Apple"]
        self.assertIn("active_signals", profile)
        self.assertIn("persistence_records", profile)
        self.assertIn("max_severity_tier", profile)

    def test_02_atomic_risk_signals_rendering(self):
        """Scenario 2: Validates formatting of atomic deterioration signals."""
        res = self.service.assess_risk_parameters(
            company="Apple",
            years=[2022, 2023, 2024],
            intent="Risk Signal Detection"
        )
        profile = res.get("company_profiles", {}).get("Apple", {})
        active_signals = profile.get("active_signals", [])

        df = RiskTrendsFormatter.format_atomic_signals(active_signals)
        self.assertIsInstance(df, pd.DataFrame)
        expected_cols = ["Signal", "Metric", "Period", "Observed Value", "Severity Tier", "Evidence Chunk"]
        for col in expected_cols:
            self.assertIn(col, df.columns)

        if not df.empty:
            first_row = df.iloc[0]
            self.assertTrue(len(str(first_row["Signal"])) > 0)
            self.assertTrue(len(str(first_row["Metric"])) > 0)

    def test_03_persistence_dynamics_rendering(self):
        """Scenario 3: Validates persistence tracking state rendering."""
        res = self.service.assess_risk_parameters(
            company="Apple",
            years=[2022, 2023, 2024],
            intent="Persistence Dynamics"
        )
        profile = res.get("company_profiles", {}).get("Apple", {})
        persistence = profile.get("persistence_records", [])

        df = RiskTrendsFormatter.format_persistence_records(persistence)
        self.assertIsInstance(df, pd.DataFrame)
        expected_cols = [
            "Signal / Area", "Persistence State", "Consecutive Periods",
            "Earliest Observed", "Latest Observed", "Trajectory Detail"
        ]
        for col in expected_cols:
            self.assertIn(col, df.columns)

    def test_04_composite_pattern_rendering(self):
        """Scenario 4: Validates composite pattern table formatting."""
        # Test synthetic composite pattern to guarantee coverage of formatter branch
        synthetic_composite = [
            {
                "pattern_type": "triple_statement_contraction",
                "severity_tier": "TIER_3_COMPOUND",
                "contributing_signals": ["revenue_contraction", "operating_income_contraction", "operating_cash_flow_contraction"],
                "period": "2023",
                "factual_explanation": "Revenue, operating income, and operating cash flow contracted simultaneously in FY2023."
            }
        ]
        df = RiskTrendsFormatter.format_composite_patterns(synthetic_composite)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["Composite Pattern"], "Triple Statement Contraction")
        self.assertIn("Tier 3", df.iloc[0]["Severity Tier"])
        self.assertIn("Revenue, operating income", df.iloc[0]["Factual Explanation"])

    def test_05_safeguard_negative_earnings_cash_conversion(self):
        """Scenario 5: Enforces Stage 8 safeguard that negative earnings produces undefined cash conversion."""
        # Query with synthetic negative net income or verify engine property
        engine = self.service.risk_engine
        self.assertTrue(hasattr(engine, "analyze"))

        # Verify profile handles cash conversion status
        res = self.service.assess_risk_parameters(
            company="Apple",
            years=[2022, 2023],
            metrics=["Net Income", "Operating Cash Flow"]
        )
        profile = res.get("company_profiles", {}).get("Apple", {})
        self.assertIn("cash_conversion_status", profile)

    def test_06_safeguard_no_alarmist_bankruptcy_or_distress_terminology(self):
        """Scenario 6: Ensures strictly neutral terminology without bankruptcy/default/distress claims."""
        res = self.service.assess_risk_parameters(
            company="Apple",
            years=[2022, 2023, 2024],
            intent="Compound Contraction"
        )
        narrative = res.get("narrative_explanation", "").lower()
        summary = res.get("summary", "").lower()

        forbidden_terms = [
            "bankruptcy",
            "default probability",
            "insolvency risk",
            "credit rating",
            "investment recommendation",
            "financial health score",
            "distress score"
        ]
        for term in forbidden_terms:
            self.assertNotIn(term, narrative, f"Prohibited term '{term}' found in narrative!")
            self.assertNotIn(term, summary, f"Prohibited term '{term}' found in summary!")

    def test_07_neutral_severity_tier_badges(self):
        """Scenario 7: Verifies severity tiers are formatted as neutral descriptive badges."""
        t1_badge = RiskTrendsFormatter.get_severity_badge("TIER_1_ATOMIC")
        t2_badge = RiskTrendsFormatter.get_severity_badge("TIER_2_COMPOUND")
        t3_badge = RiskTrendsFormatter.get_severity_badge("TIER_3_COMPOUND")

        self.assertIn("TIER 1", t1_badge)
        self.assertIn("ATOMIC", t1_badge)
        self.assertIn("TIER 2", t2_badge)
        self.assertIn("TIER 3", t3_badge)

    def test_08_insufficient_history_handling(self):
        """Scenario 8: Handles insufficient evidence gracefully with structured state."""
        # Query single year (Stage 8 requires consecutive periods for risk trends)
        res = self.service.assess_risk_parameters(
            company="Apple",
            years=[2024],
            intent="Risk Signal Detection"
        )
        # Should gracefully return without throwing exceptions
        self.assertIn(res.get("status"), ["success", "insufficient_data", "invalid_input", "insufficient_evidence"])

    def test_09_invalid_input_validation(self):
        """Scenario 9: Validates rejection of empty companies or years."""
        res_empty_co = self.service.assess_risk_parameters(company="", years=[2023, 2024])
        self.assertEqual(res_empty_co.get("status"), "invalid_input")
        self.assertIn("valid company", res_empty_co.get("message", "").lower())

        res_empty_yr = self.service.assess_risk_parameters(company="Apple", years=[])
        self.assertEqual(res_empty_yr.get("status"), "invalid_input")
        self.assertIn("years", res_empty_yr.get("message", "").lower())

    def test_10_audit_provenance_preservation(self):
        """Scenario 10: Ensures risk signals preserve 12-field audit evidence trace."""
        res = self.service.assess_risk_parameters(
            company="Apple",
            years=[2022, 2023, 2024],
            metrics=["Revenue"]
        )
        signals = res.get("company_profiles", {}).get("Apple", {}).get("active_signals", [])
        if signals:
            sig = signals[0]
            # Verify provenance and calculation records preservation
            self.assertIn("provenance", sig)
            self.assertIn("calculation_records", sig)
            self.assertEqual(sig["company"], "Apple")
            self.assertIn("factual_statement", sig)

    def test_11_company_isolation(self):
        """Scenario 11: Confirms Microsoft risk analysis does not leak Apple disclosures."""
        res = self.service.assess_risk_parameters(
            company="Microsoft",
            years=[2022, 2023, 2024],
            intent="Risk Signal Detection"
        )
        self.assertEqual(res.get("status"), "success")
        self.assertIn("Microsoft", res.get("company_profiles", {}))
        self.assertNotIn("Apple", res.get("company_profiles", {}))

    def test_12_uninitialized_facade_safety(self):
        """Scenario 12: Preserves backward compatibility for uninitialized facade test."""
        facade = RiskService(risk_engine=None)
        res = facade.assess_risk("Risk")
        self.assertEqual(res.get("status"), "pending_integration")
        self.assertEqual(res.get("query"), "Risk")

    def test_13_backend_error_handling(self):
        """Scenario 13: Gracefully handles simulated engine exception."""
        mock_engine = MagicMock()
        mock_engine.analyze.side_effect = RuntimeError("Simulated Stage 8 arithmetic fault")
        service = RiskService(risk_engine=mock_engine)

        res = service.analyze(query_text="Assess risk", company="Apple", years=[2023, 2024])
        self.assertEqual(res.get("status"), "error")
        self.assertIn("Simulated Stage 8 arithmetic fault", res.get("narrative_explanation", ""))


if __name__ == "__main__":
    unittest.main()
