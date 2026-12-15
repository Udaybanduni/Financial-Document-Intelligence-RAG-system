"""
Unit Tests for Stage 6 Phase 5: Financial Analytics Engine
==========================================================
Validates:
  A. Single-company revenue YoY
  B. Multi-year revenue trend
  C. Operating margin
  D. Net margin
  E. CAGR
  F. Apple vs Microsoft comparison
  G. Missing financial year
  H. Missing metric
  I. Ambiguous extraction propagation
  J. Company isolation
  K. document_year vs financial_year
  L. Citation/provenance propagation
  M. Unresolved unit propagation
  N. Zero-base calculation propagation
  O. Unsupported/invalid analytics request handling
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from rag.evidence import EvidenceItem, EvidencePack
from analytics.metric_types import FinancialMetricType
from analytics.analytics_engine import FinancialAnalyticsEngine, FinancialAnalyticsResponse


class TestFinancialAnalyticsEngine(unittest.TestCase):
    """Test suite for FinancialAnalyticsEngine."""

    def setUp(self):
        self.engine = FinancialAnalyticsEngine()

    def test_01_single_company_revenue_yoy(self):
        """Validates A (Single-company revenue YoY change)."""
        query = "How much did Apple's revenue change from 2023 to 2024?"
        apple_table = (
            "(In millions)\n"
            "Years Ended September 30,                2024       2023\n"
            "Total net sales                      $ 383,285  $ 394,328\n"
        )
        item = EvidenceItem(
            chunk_id="chunk_a_yoy",
            company="Apple",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Consolidated Statements of Operations",
            pages=[45],
            text=apple_table,
            source_file="Apple_2024_10k.pdf"
        )

        resp = self.engine.analyze(query, evidence_items=[item])

        self.assertEqual(resp.intent, "yoy_growth")
        self.assertEqual(resp.status, "success")
        self.assertEqual(resp.companies, ["Apple"])
        self.assertEqual(resp.target_years, [2023, 2024])
        self.assertEqual(len(resp.calculation_records), 2)  # YoY and absolute change

        yoy_calc = next(c for c in resp.calculation_records if c.calculation_type == "yoy_growth")
        self.assertEqual(yoy_calc.result_value, -2.80)
        self.assertIn("-2.80%", resp.narrative_summary)

    def test_02_multi_year_revenue_trend(self):
        """Validates B (Multi-year revenue trend)."""
        query = "Show Microsoft's revenue from 2022 to 2024."
        msft_table = (
            "(In millions)\n"
            "Years Ended June 30,                     2024       2023       2022\n"
            "Total revenue                        $ 245,122  $ 211,915  $ 198,270\n"
        )
        item = EvidenceItem(
            chunk_id="chunk_m_trend",
            company="Microsoft",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Financial Statements",
            pages=[62],
            text=msft_table,
            source_file="Microsoft_2024_10k.pdf"
        )

        resp = self.engine.analyze(query, evidence_items=[item])

        self.assertEqual(resp.intent, "multi_year_trend")
        self.assertEqual(resp.status, "success")
        self.assertEqual(resp.target_years, [2022, 2023, 2024])
        self.assertIsNotNone(resp.comparison_table)
        self.assertEqual(len(resp.comparison_table), 2)  # 2022-2023, 2023-2024

        cagr_calc = next((c for c in resp.calculation_records if c.calculation_type == "cagr"), None)
        self.assertIsNotNone(cagr_calc)
        self.assertEqual(cagr_calc.result_value, 11.19)

    def test_03_operating_margin_calculation(self):
        """Validates C (Operating margin calculation)."""
        query = "What was Apple's operating margin in 2024?"
        table_text = (
            "(In millions)\n"
            "Years Ended September 30, 2024\n"
            "Total net sales: $ 383,285\n"
            "Operating income: $ 114,301\n"
        )
        item = EvidenceItem(
            chunk_id="chunk_a_margin",
            company="Apple",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Consolidated Statements of Operations",
            pages=[45],
            text=table_text,
            source_file="Apple_2024_10k.pdf"
        )

        resp = self.engine.analyze(query, evidence_items=[item])

        self.assertEqual(resp.intent, "margin_analysis")
        self.assertEqual(resp.status, "success")
        margin_calc = resp.calculation_records[0]
        self.assertEqual(margin_calc.calculation_type, "margin")
        self.assertEqual(margin_calc.result_value, 29.82)
        self.assertIn("29.82%", resp.narrative_summary)

    def test_04_net_margin_calculation(self):
        """Validates D (Net profit margin calculation)."""
        query = "What was Alphabet's net profit margin in 2024?"
        table_text = (
            "(In millions)\n"
            "Years Ended December 31, 2024\n"
            "Revenues: $ 352,583\n"
            "Net income: $ 96,995\n"
        )
        item = EvidenceItem(
            chunk_id="chunk_alpha_net",
            company="Alphabet",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Financial Statements",
            pages=[75],
            text=table_text,
            source_file="alphabet_2024.pdf"
        )

        resp = self.engine.analyze(query, evidence_items=[item])

        self.assertEqual(resp.intent, "margin_analysis")
        self.assertEqual(resp.status, "success")
        margin_calc = resp.calculation_records[0]
        # 96,995 / 352,583 * 100 = 27.51%
        self.assertEqual(margin_calc.result_value, 27.51)

    def test_05_cagr_calculation(self):
        """Validates E (Compound Annual Growth Rate calculation)."""
        query = "What was Microsoft's revenue CAGR from 2022 to 2024?"
        table_text = (
            "(In millions)\n"
            "Years Ended June 30, 2024 2022\n"
            "Total revenue $ 245,122 $ 198,270\n"
        )
        item = EvidenceItem(
            chunk_id="chunk_m_cagr",
            company="Microsoft",
            document_year=2024,
            financial_year=2024,
            section="Item 8",
            pages=[62],
            text=table_text,
            source_file="Microsoft_2024_10k.pdf"
        )

        resp = self.engine.analyze(query, evidence_items=[item])

        self.assertEqual(resp.intent, "cagr")
        self.assertEqual(resp.status, "success")
        self.assertEqual(len(resp.calculation_records), 1)
        self.assertEqual(resp.calculation_records[0].result_value, 11.19)
        self.assertIn("11.19%", resp.narrative_summary)

    def test_06_apple_vs_microsoft_comparison(self):
        """Validates F (Multi-company Apple vs Microsoft comparison)."""
        query = "Compare Apple and Microsoft revenue growth from 2023 to 2024."
        apple_table = (
            "(In millions)\n"
            "Years Ended September 30, 2024 2023\n"
            "Total net sales $ 383,285 $ 394,328\n"
        )
        msft_table = (
            "(In millions)\n"
            "Years Ended June 30, 2024 2023\n"
            "Total revenue $ 245,122 $ 211,915\n"
        )
        item_a = EvidenceItem(
            chunk_id="ca", company="Apple", document_year=2024, financial_year=2024,
            section="Item 8", pages=[45], text=apple_table, source_file="Apple_2024_10k.pdf"
        )
        item_m = EvidenceItem(
            chunk_id="cm", company="Microsoft", document_year=2024, financial_year=2024,
            section="Item 8", pages=[62], text=msft_table, source_file="Microsoft_2024_10k.pdf"
        )

        resp = self.engine.analyze(query, evidence_items=[item_a, item_m])

        self.assertEqual(resp.intent, "multi_company_comparison")
        self.assertEqual(resp.status, "success")
        self.assertEqual(resp.companies, ["Apple", "Microsoft"])
        self.assertIsNotNone(resp.comparison_table)
        self.assertEqual(len(resp.comparison_table), 2)

    def test_07_missing_financial_year(self):
        """Validates G (Missing financial year returns structured MissingEvidenceState)."""
        query = "Show Apple's revenue in FY2012."
        item = EvidenceItem(
            chunk_id="ca", company="Apple", document_year=2024, financial_year=2024,
            section="Item 8", pages=[45], text="Total net sales: $383,285 million in 2024", source_file="a.pdf"
        )

        resp = self.engine.analyze(query, evidence_items=[item])

        self.assertEqual(resp.status, "missing")
        self.assertIsNotNone(resp.missing_evidence_state)
        self.assertEqual(resp.missing_evidence_state.requested_year, 2012)
        self.assertIn("not found", resp.narrative_summary.lower())

    def test_08_missing_metric(self):
        """Validates H (Missing metric returns structured state, does not invent)."""
        query = "What was Tesla's research and development expense in 2024?"
        item = EvidenceItem(
            chunk_id="ct", company="Tesla", document_year=2024, financial_year=2024,
            section="Item 8", pages=[60], text="Total automotive revenues: $85,000 million in 2024", source_file="t.pdf"
        )

        resp = self.engine.analyze(query, evidence_items=[item])

        self.assertEqual(resp.status, "missing")
        self.assertIsNotNone(resp.missing_evidence_state)
        self.assertEqual(resp.missing_evidence_state.metric_name, "research_and_development")

    def test_09_ambiguous_extraction_propagation(self):
        """Validates I (Ambiguous extraction propagates without guessing)."""
        query = "What was Nvidia's revenue in 2024?"
        item1 = EvidenceItem(
            chunk_id="cn1", company="Nvidia", document_year=2024, financial_year=2024,
            section="Item 8. Note 12", pages=[80], text="Revenues in 2024: $60,922 million", source_file="n.pdf"
        )
        item2 = EvidenceItem(
            chunk_id="cn2", company="Nvidia", document_year=2024, financial_year=2024,
            section="Item 8. Note 14", pages=[85], text="Revenues in 2024: $26,974 million", source_file="n.pdf"
        )

        resp = self.engine.analyze(query, evidence_items=[item1, item2])

        self.assertEqual(resp.status, "ambiguous")
        self.assertIsNotNone(resp.ambiguous_extraction_state)
        self.assertIn("conflicting candidate values", resp.ambiguous_extraction_state.reason)

    def test_10_company_isolation(self):
        """Validates J (Company isolation in multi-company queries)."""
        query = "Compare Apple and Microsoft revenue growth from 2023 to 2024."
        item_a = EvidenceItem(
            chunk_id="ca", company="Apple", document_year=2024, financial_year=2024,
            section="Item 8", pages=[45], text="Total net sales: $383,285 million in 2024", source_file="a.pdf"
        )
        item_m = EvidenceItem(
            chunk_id="cm", company="Microsoft", document_year=2024, financial_year=2024,
            section="Item 8", pages=[62], text="Total revenue: $245,122 million in 2024", source_file="m.pdf"
        )

        resp = self.engine.analyze(query, evidence_items=[item_a, item_m])

        apple_vals = [v for v in resp.extracted_values if v.company == "Apple"]
        msft_vals = [v for v in resp.extracted_values if v.company == "Microsoft"]

        self.assertTrue(all(v.company == "Apple" for v in apple_vals))
        self.assertTrue(all(v.company == "Microsoft" for v in msft_vals))

    def test_11_document_year_vs_financial_year(self):
        """Validates K (document_year vs financial_year preserved)."""
        query = "How much did Apple's revenue change from 2023 to 2024?"
        table_text = (
            "(In millions)\n"
            "Years Ended September 30, 2024 2023\n"
            "Total net sales $ 383,285 $ 394,328\n"
        )
        item = EvidenceItem(
            chunk_id="ca_2025", company="Apple", document_year=2025, financial_year=2024,
            section="Item 8", pages=[45], text=table_text, source_file="Apple_2025_10k.pdf"
        )

        resp = self.engine.analyze(query, evidence_items=[item])

        v2023 = next(v for v in resp.extracted_values if v.financial_year == 2023)
        self.assertEqual(v2023.document_year, 2025)
        self.assertEqual(v2023.financial_year, 2023)

    def test_12_citation_and_provenance_propagation(self):
        """Validates L (Citations and provenance propagation)."""
        query = "How much did Apple's revenue change from 2023 to 2024?"
        table_text = (
            "(In millions)\n"
            "Years Ended September 30, 2024 2023\n"
            "Total net sales $ 383,285 $ 394,328\n"
        )
        item = EvidenceItem(
            chunk_id="chunk_apple_audit", company="Apple", document_year=2024, financial_year=2024,
            section="Item 8. Financial Statements", pages=[45], text=table_text, source_file="Apple_2024_10k.pdf"
        )

        resp = self.engine.analyze(query, evidence_items=[item])

        self.assertTrue(len(resp.citations) >= 2)
        first_cite = resp.citations[0]
        self.assertEqual(first_cite["company"], "Apple")
        self.assertEqual(first_cite["chunk_id"], "chunk_apple_audit")
        self.assertEqual(first_cite["source_file"], "Apple_2024_10k.pdf")

    def test_13_unresolved_unit_propagation(self):
        """Validates M (Unresolved unit handling raises/refuses calculation)."""
        query = "How much did Apple's revenue change from 2023 to 2024?"
        item23 = EvidenceItem(
            chunk_id="c23", company="Apple", document_year=2023, financial_year=2023,
            section="Item 8", pages=[1], text="Total net sales was 394,328 in 2023", source_file="a.pdf"
        )
        item24 = EvidenceItem(
            chunk_id="c24", company="Apple", document_year=2024, financial_year=2024,
            section="Item 8", pages=[1], text="Total net sales was 383,285 in 2024", source_file="a.pdf"
        )

        resp = self.engine.analyze(query, evidence_items=[item23, item24])

        self.assertEqual(resp.status, "error")
        self.assertIn("unresolved unit", resp.narrative_summary.lower())

    def test_14_zero_base_calculation_propagation(self):
        """Validates N (Zero base value calculation refusal)."""
        query = "How much did Apple's revenue change from 2023 to 2024?"
        table_text = (
            "(In millions)\n"
            "Years Ended September 30, 2024 2023\n"
            "Total net sales $ 100 $ 0\n"
        )
        item = EvidenceItem(
            chunk_id="c_zero", company="Apple", document_year=2024, financial_year=2024,
            section="Item 8", pages=[1], text=table_text, source_file="a.pdf"
        )

        resp = self.engine.analyze(query, evidence_items=[item])

        self.assertEqual(resp.status, "error")
        self.assertIn("zero", resp.narrative_summary.lower())

    def test_15_unsupported_or_invalid_analytics_request(self):
        """Validates O (Unsupported or invalid request handling)."""
        query = "Hello world, what is the weather today?"
        resp = self.engine.analyze(query, evidence_items=[])

        self.assertEqual(resp.status, "error")
        self.assertEqual(resp.intent, "unsupported")
        self.assertIn("Could not identify", resp.narrative_summary)


if __name__ == "__main__":
    unittest.main()
