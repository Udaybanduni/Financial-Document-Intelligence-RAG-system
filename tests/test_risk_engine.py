"""
Tests for RiskIntelligenceEngine (Stage 8)
===========================================
Validates:
  - Query interpretation (companies, metrics, year spans, intents)
  - Orchestration across signal detector, persistence analyzer, composite analyzer, and benchmarker
  - Pre-extracted values and Stage 5 EvidenceItem processing
  - Insufficient evidence handling and structured abstention
  - Pure non-causal grounded narrative generation and safety notices
  - Zero alarmist language ("The company is high risk" forbidden)
  - Full audit serialization (to_dict)
  - Custom threshold configuration
"""

import os
import sys
import unittest
from typing import List, Dict, Any

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from rag.evidence import EvidenceItem
from analytics.extractor import ExtractedFinancialValue
from analytics.metric_types import FinancialMetricType
from risk_intelligence.risk_types import (
    RiskIntelligenceThresholds,
    DEFAULT_RISK_THRESHOLDS,
    RiskSignalType,
    RiskSeverityTier,
    FinancialRiskIntelligenceResponse
)
from risk_intelligence.risk_engine import RiskIntelligenceEngine


class TestRiskIntelligenceEngine(unittest.TestCase):

    def _make_val(self, company: str, metric: str, year: int, val: float, chunk_id: str = "c1") -> ExtractedFinancialValue:
        return ExtractedFinancialValue(
            company=company,
            financial_year=year,
            document_year=year,
            metric_name=metric,
            raw_token=str(val),
            raw_value=val,
            unit="USD",
            normalized_usd=val,
            source_file=f"{company.lower()}_{year}_10k.pdf",
            page=1,
            chunk_id=chunk_id,
            section="Item 8"
        )

    def setUp(self):
        self.engine = RiskIntelligenceEngine()

        # Synthetic extracted values for Apple 2021-2023
        # 2022 -> 2023: Revenue 394328 -> 383285 (-2.80% contraction)
        # Operating Income: 119437 -> 114301 (-4.30% contraction)
        # Net Income: 99803 -> 96995 (-2.81% contraction)
        # Operating Cash Flow: 122151 -> 110543 (-9.50% contraction)
        # Operating Margin: 30.29 -> 29.82 (-47 bps)
        self.apple_extracted = [
            self._make_val("Apple", "revenue", 2021, 365817.0, "chunk_a1"),
            self._make_val("Apple", "revenue", 2022, 394328.0, "chunk_a2"),
            self._make_val("Apple", "revenue", 2023, 383285.0, "chunk_a3"),

            self._make_val("Apple", "operating_income", 2021, 108949.0, "chunk_a4"),
            self._make_val("Apple", "operating_income", 2022, 119437.0, "chunk_a5"),
            self._make_val("Apple", "operating_income", 2023, 114301.0, "chunk_a6"),

            self._make_val("Apple", "net_income", 2021, 94680.0, "chunk_a7"),
            self._make_val("Apple", "net_income", 2022, 99803.0, "chunk_a8"),
            self._make_val("Apple", "net_income", 2023, 96995.0, "chunk_a9"),

            self._make_val("Apple", "operating_cash_flow", 2021, 104038.0, "chunk_a10"),
            self._make_val("Apple", "operating_cash_flow", 2022, 122151.0, "chunk_a11"),
            self._make_val("Apple", "operating_cash_flow", 2023, 110543.0, "chunk_a12"),

            self._make_val("Apple", "operating_margin", 2021, 29.78, "chunk_a13"),
            self._make_val("Apple", "operating_margin", 2022, 30.29, "chunk_a14"),
            self._make_val("Apple", "operating_margin", 2023, 29.82, "chunk_a15"),
        ]

        # Synthetic values for Microsoft
        self.msft_extracted = [
            self._make_val("Microsoft", "revenue", 2022, 198270.0, "chunk_m1"),
            self._make_val("Microsoft", "revenue", 2023, 211915.0, "chunk_m2"),
            self._make_val("Microsoft", "operating_income", 2022, 83383.0, "chunk_m3"),
            self._make_val("Microsoft", "operating_income", 2023, 88523.0, "chunk_m4"),
            self._make_val("Microsoft", "net_income", 2022, 72738.0, "chunk_m5"),
            self._make_val("Microsoft", "net_income", 2023, 72361.0, "chunk_m6"),
            self._make_val("Microsoft", "operating_cash_flow", 2022, 89035.0, "chunk_m7"),
            self._make_val("Microsoft", "operating_cash_flow", 2023, 87582.0, "chunk_m8"),
        ]

    def test_interpret_query_companies_and_year_span(self):
        """Verifies query parsing for company aliases, metrics, and hyphenated year span."""
        parsed = self.engine.interpret_query("Analyze Apple revenue and operating margin risk signals from 2021 to 2023")
        self.assertEqual(parsed["companies"], ["Apple"])
        self.assertIn("revenue", parsed["metrics"])
        self.assertIn("operating_margin", parsed["metrics"])
        self.assertEqual(parsed["years"], [2021, 2022, 2023])

    def test_interpret_query_intents(self):
        """Verifies intent routing for peer comparison, composite patterns, and persistence."""
        # Peer comparison
        q_peer = "Compare Apple and Microsoft risk signals"
        self.assertEqual(self.engine.interpret_query(q_peer)["intent"], "peer_risk_comparison")

        # Composite patterns
        q_comp = "Did Apple experience a margin squeeze or compound contraction in 2023?"
        self.assertEqual(self.engine.interpret_query(q_comp)["intent"], "composite_risk")

        # Persistence
        q_persist = "Evaluate whether revenue contraction is accelerating or persistent for Apple"
        self.assertEqual(self.engine.interpret_query(q_persist)["intent"], "risk_persistence")

    def test_analyze_insufficient_evidence_state(self):
        """Verifies graceful structured abstention when no evidence or extracted values are provided."""
        resp = self.engine.analyze("Analyze Tesla risk signals in 2023")
        self.assertEqual(resp.status, "insufficient_evidence")
        self.assertIn("insufficient_evidence_state", resp.__dict__)
        self.assertEqual(resp.insufficient_evidence_state["company"], "Tesla")
        self.assertEqual(len(resp.company_profiles), 0)
        self.assertIn("Unable to perform risk intelligence", resp.narrative_explanation)

    def test_analyze_single_company_pre_extracted(self):
        """Verifies risk intelligence orchestration on pre-extracted values for Apple."""
        query = "Analyze Apple risk signals and composite contractions from 2021 to 2023"
        resp = self.engine.analyze(query, extracted_values=self.apple_extracted)

        self.assertEqual(resp.status, "success")
        self.assertIn("Apple", resp.company_profiles)
        prof = resp.company_profiles["Apple"]

        # In 2023 Apple had revenue contraction (-2.80%), OI contraction (-4.30%), NI contraction (-2.81%), OCF contraction (-9.50%)
        # All 3 statements contracted simultaneously -> TRIPLE_STATEMENT_CONTRACTION
        active_types = [s.signal_type for s in prof.active_signals]
        self.assertIn(RiskSignalType.REVENUE_CONTRACTION, active_types)
        self.assertIn(RiskSignalType.OPERATING_INCOME_CONTRACTION, active_types)
        self.assertIn(RiskSignalType.OPERATING_CASH_FLOW_CONTRACTION, active_types)

        # Composite pattern should include Triple-Statement Contraction
        self.assertTrue(any(cp.composite_type.value == "triple_statement_contraction" for cp in prof.composite_patterns))
        self.assertEqual(prof.max_severity_tier, RiskSeverityTier.TIER_3_COMPOUND)

    def test_analyze_peer_cohort_execution(self):
        """Verifies peer comparison orchestration when >= 2 companies are analyzed."""
        query = "Compare Apple and Microsoft risk signals from 2022 to 2023"
        combined_vals = self.apple_extracted + self.msft_extracted
        resp = self.engine.analyze(query, extracted_values=combined_vals)

        self.assertEqual(resp.status, "success")
        self.assertIsNotNone(resp.risk_incidence_comparison)
        self.assertEqual(len(resp.risk_incidence_comparison.company_profiles), 2)
        self.assertEqual(
            resp.risk_incidence_comparison.ordering_description,
            "ranking by observed risk-signal incidence within the evaluated cohort"
        )

    def test_non_causal_narrative_rules(self):
        """
        Validates narrative compliance:
          - No alarmist wording ("The company is high risk" forbidden)
          - No ungrounded distress or bankruptcy probability claims
          - Contains mandatory Stage 8 non-causal safety notice
        """
        query = "Analyze Apple financial risks in 2023"
        resp = self.engine.analyze(query, extracted_values=self.apple_extracted)
        narrative = resp.narrative_explanation

        # Factual, non-evaluative
        self.assertNotIn("The company is high risk", narrative)
        self.assertNotIn("bankruptcy", narrative.lower())
        self.assertNotIn("distress probability", narrative.lower())
        self.assertIn("Stage 8 safety rules", narrative)
        self.assertIn("Item 7 MD&A", narrative)

    def test_analyze_from_evidence_items(self):
        """Verifies extraction and signal detection from raw EvidenceItem chunks."""
        # Simulated comparative table chunk containing Apple's 2022 and 2023 metrics
        text = (
            "(In millions)\n"
            "Years Ended September 30,                2023       2022\n"
            "Total net sales                       $ 383,285  $ 394,328\n"
            "Operating income                      $ 114,301  $ 119,437\n"
        )
        item = EvidenceItem(
            chunk_id="chunk_table_apple",
            company="Apple",
            document_year=2023,
            financial_year=2023,
            section="Item 8. Consolidated Financial Statements",
            pages=[32],
            text=text,
            source_file="apple_2023_10k.pdf",
            rerank_score=0.95
        )
        resp = self.engine.analyze("Analyze Apple risk signals in 2023", evidence_items=[item])
        self.assertEqual(resp.status, "success")
        self.assertIn("Apple", resp.company_profiles)
        self.assertTrue(len(resp.evidence_citations) > 0)
        self.assertEqual(resp.evidence_citations[0]["chunk_id"], "chunk_table_apple")

    def test_to_dict_full_response_serialization(self):
        """Verifies FinancialRiskIntelligenceResponse serialization to a JSON-ready dictionary."""
        query = "Analyze Apple risk signals"
        resp = self.engine.analyze(query, extracted_values=self.apple_extracted)
        d = resp.to_dict()

        self.assertIsInstance(d, dict)
        self.assertEqual(d["query"], query)
        self.assertEqual(d["status"], "success")
        self.assertIn("Apple", d["company_profiles"])
        self.assertIsInstance(d["limitations"], list)
        self.assertIn("Tier categories describe observed combinations", d["narrative_explanation"])

    def test_custom_thresholds_override(self):
        """Verifies that custom thresholds in RiskIntelligenceThresholds alter signal detection."""
        # Custom threshold where revenue contraction must exceed 5.0% (Apple had -2.8%)
        custom_thresholds = RiskIntelligenceThresholds(
            revenue_contraction_epsilon=5.0
        )
        custom_engine = RiskIntelligenceEngine(thresholds=custom_thresholds)
        resp = custom_engine.analyze("Analyze Apple risk signals", extracted_values=self.apple_extracted)

        apple_prof = resp.company_profiles["Apple"]
        # Revenue contraction at -2.80% is <= 5.0%, so REVENUE_CONTRACTION should NOT be triggered under custom threshold
        rev_signals = [s for s in apple_prof.active_signals if s.signal_type == RiskSignalType.REVENUE_CONTRACTION]
        self.assertEqual(len(rev_signals), 0)


if __name__ == "__main__":
    unittest.main()
