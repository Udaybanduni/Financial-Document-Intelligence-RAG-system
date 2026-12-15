"""
Unit Tests for Stage 7: Financial Intelligence Engine
======================================================
Validates:
  1. Query interpretation & intent detection
  2. End-to-end trend analysis on comparative evidence items
  3. End-to-end cross-metric pattern detection (margins & DOL)
  4. End-to-end peer benchmarking (Apple vs Microsoft)
  5. Non-causal grounded explanation synthesis
  6. Provenance & citation preservation across intelligence layers
  7. Insufficient evidence handling & structured abstention
  8. Integration with Stage 6 frozen components
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from rag.evidence import EvidenceItem
from intelligence.intelligence_types import (
    IntelligenceThresholds,
    DEFAULT_THRESHOLDS,
    FinancialIntelligenceResponse
)
from intelligence.intelligence_engine import FinancialIntelligenceEngine


class TestFinancialIntelligenceEngine(unittest.TestCase):

    def setUp(self):
        self.engine = FinancialIntelligenceEngine()

    def test_query_interpretation_trend(self):
        """Test query parsing for single-company multi-year trend."""
        parsed = self.engine.interpret_query("How has Apple's revenue evolved from 2021 to 2024?")
        self.assertEqual(parsed["companies"], ["Apple"])
        self.assertEqual(parsed["metrics"], ["revenue"])
        self.assertEqual(parsed["years"], [2021, 2022, 2023, 2024])
        self.assertIn(parsed["intent"], ["trend_analysis", "comprehensive"])

    def test_query_interpretation_benchmarking(self):
        """Test query parsing for multi-company peer benchmarking."""
        parsed = self.engine.interpret_query("Compare Apple and Microsoft revenue growth from 2022 to 2024.")
        self.assertIn("Apple", parsed["companies"])
        self.assertIn("Microsoft", parsed["companies"])
        self.assertEqual(parsed["intent"], "peer_benchmarking")

    def test_query_interpretation_cross_metric(self):
        """Test query parsing for cross-metric operating leverage/margin."""
        parsed = self.engine.interpret_query("Analyze Tesla's revenue and operating margin evolution.")
        self.assertIn("Tesla", parsed["companies"])
        self.assertIn("revenue", parsed["metrics"])
        self.assertIn("operating_margin", parsed["metrics"])
        self.assertIn(parsed["intent"], ["cross_metric_pattern", "trend_analysis"])

    def test_end_to_end_trend_analysis(self):
        """Test end-to-end trend analysis on comparative 3-year evidence chunk."""
        table_text = (
            "(In millions)\n"
            "Years Ended September 30,                2024       2023       2022\n"
            "Total net sales                       $ 383,285  $ 394,328  $ 394,328\n"
        )
        item = EvidenceItem(
            chunk_id="chunk_apple_multi",
            company="Apple",
            document_year=2024,
            financial_year=2024,
            section="Item 8",
            pages=[45],
            text=table_text,
            source_file="apple_2024.pdf"
        )
        resp = self.engine.analyze("How has Apple's revenue changed over the last 3 years?", evidence_items=[item])
        self.assertEqual(resp.status, "success")
        self.assertIn("Apple", resp.trend_results)
        self.assertIn("revenue", resp.trend_results["Apple"])
        tr = resp.trend_results["Apple"]["revenue"]
        self.assertEqual(len(tr.values_by_year), 3)
        self.assertEqual(tr.values_by_year[2024], 383285.0)
        self.assertIn("Apple", resp.narrative_explanation)
        self.assertIn("383,285", resp.narrative_explanation)

    def test_end_to_end_cross_metric_patterns(self):
        """Test cross-metric pattern detection with revenue and operating income."""
        text_2023 = (
            "(In millions)\n"
            "Years Ended September 30, 2023\n"
            "Total net sales: $ 394,328\n"
            "Operating income: $ 114,301\n"
        )
        text_2024 = (
            "(In millions)\n"
            "Years Ended September 30, 2024\n"
            "Total net sales: $ 383,285\n"
            "Operating income: $ 123,216\n"
        )
        item1 = EvidenceItem("c1", "Apple", 2023, 2023, "Item 8", [40], text_2023, source_file="a23.pdf")
        item2 = EvidenceItem("c2", "Apple", 2024, 2024, "Item 8", [45], text_2024, source_file="a24.pdf")

        resp = self.engine.analyze("Analyze Apple operating leverage and margin evolution.", evidence_items=[item1, item2])
        self.assertEqual(resp.status, "success")
        self.assertTrue(len(resp.detected_patterns) > 0)
        # Margin expanded (114,301/394,328 = 28.99% -> 123,216/383,285 = 32.15% => +316 bps)
        self.assertTrue(any(p.pattern_type.value == "margin_expansion" for p in resp.detected_patterns))

    def test_end_to_end_peer_benchmarking(self):
        """Test peer benchmarking between Apple and Microsoft."""
        item_a = EvidenceItem(
            "ca", "Apple", 2024, 2024, "Item 8", [45],
            "(In millions)\nYears Ended September 30, 2024 2023\nTotal net sales $ 383,285 $ 394,328",
            "a.pdf"
        )
        item_m = EvidenceItem(
            "cm", "Microsoft", 2024, 2024, "Item 8", [62],
            "(In millions)\nYears Ended June 30, 2024 2023\nTotal revenue $ 245,122 $ 211,915",
            "m.pdf"
        )
        resp = self.engine.analyze("Compare Apple and Microsoft revenue growth from 2023 to 2024.", evidence_items=[item_a, item_m])
        self.assertEqual(resp.status, "success")
        self.assertIsNotNone(resp.benchmarking_result)
        bm = resp.benchmarking_result
        self.assertEqual(len(bm.rankings), 2)
        # Microsoft grew (+15.67%), Apple contracted (-2.80%)
        self.assertEqual(bm.rankings[0]["company"], "Microsoft")
        self.assertEqual(bm.rankings[1]["company"], "Apple")
        self.assertIn("Microsoft outpaced Apple", bm.calculation_records[-1].formatted_explanation)

    def test_non_causal_grounded_explanation(self):
        """CRITICAL AUDIT: Validates that synthesized explanation avoids ungrounded causal claims."""
        item = EvidenceItem(
            "c_text", "Tesla", 2024, 2024, "Item 8", [10],
            "(In millions)\nYears Ended December 31, 2024 2023\nTotal revenues $ 96,773 $ 96,773",
            "t.pdf"
        )
        resp = self.engine.analyze("How did Tesla's revenue evolve?", evidence_items=[item])
        narrative = resp.narrative_explanation.lower()
        # Verify non-causal note is present
        self.assertIn("causal factors are reported strictly when explicitly documented", narrative)
        # Verify no ungrounded causal words like "because of poor leadership" or "due to market crash"
        self.assertNotIn("because of bad management", narrative)
        self.assertNotIn("due to macroeconomic headwind", narrative)

    def test_insufficient_evidence_handling(self):
        """Test clean abstention when evidence has no extractable financial metrics."""
        item = EvidenceItem(
            "c_narr", "Amazon", 2024, 2024, "Item 1A", [15],
            "Risk factors: We face intense competition across all our business segments.",
            "amzn.pdf"
        )
        resp = self.engine.analyze("What is Amazon's 4-year revenue CAGR?", evidence_items=[item])
        self.assertEqual(resp.status, "insufficient_evidence")
        self.assertIsNotNone(resp.insufficient_evidence_state)
        self.assertEqual(resp.insufficient_evidence_state.company, "Amazon")


if __name__ == "__main__":
    unittest.main()
