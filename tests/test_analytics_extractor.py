"""
Unit Tests for Stage 6 Phase 3: Financial Metric Extractor
==========================================================
Validates:
  A. Revenue extraction
  B. Operating income extraction
  C. Net income extraction
  D. EPS extraction
  E. R&D extraction
  F. Percentage metric extraction
  G. Million/billion context
  H. Accounting negative
  I. Comparative 3-year table
  J. document_year vs financial_year distinction
  K. Missing metric handling (structured MissingEvidenceState)
  L. Ambiguous candidate handling (structured AmbiguousExtractionState)
  M. Complete provenance preservation (12 fields)
  N. Company preservation and isolation
  O. Unresolved unit handling (no silent guessing)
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
from analytics.extractor import (
    FinancialMetricExtractor,
    ExtractedFinancialValue,
    MissingEvidenceState,
    AmbiguousExtractionState,
    MetricExtractionResponse
)


class TestFinancialMetricExtractor(unittest.TestCase):
    """Test suite for FinancialMetricExtractor."""

    def test_01_comparative_3_year_table_and_year_distinction(self):
        """Validates I (Comparative 3-year table), J (doc vs fin year), A (Revenue), and G (million context)."""
        table_text = (
            "(In millions)\n"
            "Years Ended December 31,                2024       2023       2022\n"
            "Revenues                             $ 352,583  $ 307,394  $ 282,836\n"
        )
        item = EvidenceItem(
            chunk_id="chunk_alpha_01",
            company="Alphabet",
            document_year=2025,  # Filing is from 2025 10-K
            financial_year=2024,
            section="Item 8. Financial Statements and Supplementary Data",
            pages=[72],
            text=table_text,
            source_file="alphabet_2025.pdf"
        )

        resp = FinancialMetricExtractor.extract_from_evidence_items(
            items=[item],
            metric=FinancialMetricType.REVENUE
        )

        self.assertEqual(resp.status, "success")
        self.assertEqual(len(resp.values), 3)

        # Map by financial year
        val_map = {v.financial_year: v for v in resp.values}
        self.assertIn(2024, val_map)
        self.assertIn(2023, val_map)
        self.assertIn(2022, val_map)

        # Verify 2024: doc year = 2025, fin year = 2024
        v2024 = val_map[2024]
        self.assertEqual(v2024.document_year, 2025)
        self.assertEqual(v2024.financial_year, 2024)
        self.assertEqual(v2024.raw_value, 352583.0)
        self.assertEqual(v2024.unit, "million")
        self.assertEqual(v2024.normalized_usd, 352583000000.0)

        # Verify 2023: doc year = 2025, fin year = 2023
        v2023 = val_map[2023]
        self.assertEqual(v2023.document_year, 2025)
        self.assertEqual(v2023.financial_year, 2023)
        self.assertEqual(v2023.raw_value, 307394.0)
        self.assertEqual(v2023.unit, "million")
        self.assertEqual(v2023.normalized_usd, 307394000000.0)

        # Verify 2022: doc year = 2025, fin year = 2022
        v2022 = val_map[2022]
        self.assertEqual(v2022.document_year, 2025)
        self.assertEqual(v2022.financial_year, 2022)
        self.assertEqual(v2022.raw_value, 282836.0)
        self.assertEqual(v2022.unit, "million")

    def test_02_operating_income_and_accounting_negatives(self):
        """Validates B (Operating Income) and H (Accounting Negative Parentheses)."""
        table_text = (
            "(In millions)\n"
            "Years Ended December 31,                2024       2023\n"
            "Operating income (loss)              $ (1,234)  $  5,678\n"
        )
        item = EvidenceItem(
            chunk_id="chunk_test_02",
            company="Tesla",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Consolidated Statements of Operations",
            pages=[60],
            text=table_text,
            source_file="tesla_2024.pdf"
        )

        resp = FinancialMetricExtractor.extract_from_evidence_items(
            items=[item],
            metric=FinancialMetricType.OPERATING_INCOME,
            target_year=2024
        )
        self.assertEqual(resp.status, "success")
        self.assertIsNotNone(resp.primary_value)
        self.assertEqual(resp.primary_value.financial_year, 2024)
        self.assertEqual(resp.primary_value.raw_value, -1234.0)
        self.assertEqual(resp.primary_value.unit, "million")
        self.assertEqual(resp.primary_value.normalized_usd, -1234000000.0)

    def test_03_net_income_extraction(self):
        """Validates C (Net income extraction)."""
        table_text = (
            "(In millions)\n"
            "Years Ended December 31,                2024       2023\n"
            "Net income                           $ 96,995   $ 73,795\n"
        )
        item = EvidenceItem(
            chunk_id="chunk_test_03",
            company="Alphabet",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Consolidated Statements of Income",
            pages=[75],
            text=table_text,
            source_file="alphabet_2024.pdf"
        )

        resp = FinancialMetricExtractor.extract_from_evidence_items(
            items=[item],
            metric="net_income",
            target_year=2024
        )
        self.assertEqual(resp.status, "success")
        self.assertEqual(resp.primary_value.raw_value, 96995.0)
        self.assertEqual(resp.primary_value.metric_name, "net_income")

    def test_04_diluted_eps_extraction(self):
        """Validates D (EPS extraction)."""
        table_text = (
            "Years Ended December 31,                2024       2023\n"
            "Diluted earnings per share           $    8.05  $    5.80\n"
        )
        item = EvidenceItem(
            chunk_id="chunk_test_04",
            company="Alphabet",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Consolidated Statements of Income",
            pages=[75],
            text=table_text,
            source_file="alphabet_2024.pdf"
        )

        resp = FinancialMetricExtractor.extract_from_evidence_items(
            items=[item],
            metric=FinancialMetricType.DILUTED_EPS,
            target_year=2024
        )
        self.assertEqual(resp.status, "success")
        self.assertEqual(resp.primary_value.raw_value, 8.05)
        self.assertEqual(resp.primary_value.unit, "usd_per_share")

    def test_05_research_and_development_extraction(self):
        """Validates E (R&D extraction)."""
        text = "Research and development expense was $45,427 million in 2024."
        item = EvidenceItem(
            chunk_id="chunk_test_05",
            company="Alphabet",
            document_year=2024,
            financial_year=2024,
            section="Item 7. Management's Discussion and Analysis",
            pages=[38],
            text=text,
            source_file="alphabet_2024.pdf"
        )

        resp = FinancialMetricExtractor.extract_from_evidence_items(
            items=[item],
            metric=FinancialMetricType.RESEARCH_AND_DEVELOPMENT,
            target_year=2024
        )
        self.assertEqual(resp.status, "success")
        self.assertEqual(resp.primary_value.raw_value, 45427.0)
        self.assertEqual(resp.primary_value.unit, "million")

    def test_06_percentage_metric_extraction(self):
        """Validates F (Percentage metric extraction)."""
        text = "Gross profit margin was 44.6% in 2024."
        item = EvidenceItem(
            chunk_id="chunk_test_06",
            company="Apple",
            document_year=2024,
            financial_year=2024,
            section="Item 7. MD&A",
            pages=[32],
            text=text,
            source_file="Apple_2024_10k.pdf"
        )

        resp = FinancialMetricExtractor.extract_from_evidence_items(
            items=[item],
            metric=FinancialMetricType.GROSS_MARGIN,
            target_year=2024
        )
        self.assertEqual(resp.status, "success")
        self.assertEqual(resp.primary_value.raw_value, 44.6)
        self.assertEqual(resp.primary_value.unit, "percentage")

    def test_07_billion_context_and_segment_revenue(self):
        """Validates G (Billion context) and segment revenue."""
        text = "AWS segment revenue reached $105.3 billion in 2024."
        item = EvidenceItem(
            chunk_id="chunk_test_07",
            company="Amazon",
            document_year=2024,
            financial_year=2024,
            section="Item 7. Segment Results",
            pages=[44],
            text=text,
            source_file="Amazon_2024_10k.pdf"
        )

        resp = FinancialMetricExtractor.extract_from_evidence_items(
            items=[item],
            metric=FinancialMetricType.SEGMENT_REVENUE,
            target_year=2024
        )
        self.assertEqual(resp.status, "success")
        self.assertEqual(resp.primary_value.raw_value, 105.3)
        self.assertEqual(resp.primary_value.unit, "billion")
        self.assertEqual(resp.primary_value.normalized_usd, 105300000000.0)

    def test_08_missing_metric_returns_missing_evidence_state(self):
        """Validates K (Missing metric returns structured state, does not invent)."""
        text = "The company maintains strong cash reserves."
        item = EvidenceItem(
            chunk_id="chunk_test_08",
            company="Walmart",
            document_year=2024,
            financial_year=2024,
            section="Item 7. Liquidity",
            pages=[50],
            text=text,
            source_file="walmart_2024.pdf"
        )

        resp = FinancialMetricExtractor.extract_from_evidence_items(
            items=[item],
            metric=FinancialMetricType.OPERATING_CASH_FLOW,
            target_year=2024
        )
        self.assertEqual(resp.status, "missing")
        self.assertIsNone(resp.primary_value)
        self.assertIsNotNone(resp.missing_state)
        self.assertIsInstance(resp.missing_state, MissingEvidenceState)
        self.assertEqual(resp.missing_state.metric_name, "operating_cash_flow")
        self.assertEqual(resp.missing_state.requested_year, 2024)

    def test_09_ambiguous_candidate_handling(self):
        """Validates L (Ambiguous candidate handling returns structured AmbiguousExtractionState)."""
        # Two conflicting chunks for same metric/year with comparable confidence
        item1 = EvidenceItem(
            chunk_id="chunk_c1",
            company="Nvidia",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Note 12",
            pages=[80],
            text="Revenues in 2024: $60,922 million",
            source_file="nvidia_2024.pdf"
        )
        item2 = EvidenceItem(
            chunk_id="chunk_c2",
            company="Nvidia",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Note 14",
            pages=[85],
            text="Revenues in 2024: $26,974 million",
            source_file="nvidia_2024.pdf"
        )

        resp = FinancialMetricExtractor.extract_from_evidence_items(
            items=[item1, item2],
            metric=FinancialMetricType.REVENUE,
            target_year=2024
        )
        self.assertEqual(resp.status, "ambiguous")
        self.assertIsNone(resp.primary_value)
        self.assertIsNotNone(resp.ambiguous_state)
        self.assertIsInstance(resp.ambiguous_state, AmbiguousExtractionState)
        self.assertEqual(len(resp.ambiguous_state.candidates), 2)
        self.assertIn("conflicting candidate values", resp.ambiguous_state.reason)

    def test_10_provenance_preservation(self):
        """Validates M (Complete provenance retention across all 12 fields)."""
        text = "Revenues were $383,285 million in 2024."
        item = EvidenceItem(
            chunk_id="chunk_apple_prov",
            company="Apple",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Financial Statements",
            pages=[45],
            text=text,
            source_file="Apple_2024_10k.pdf"
        )

        resp = FinancialMetricExtractor.extract_from_evidence_items(
            items=[item],
            metric=FinancialMetricType.REVENUE,
            target_year=2024
        )
        val = resp.primary_value
        self.assertIsNotNone(val)

        # 12 provenance fields:
        self.assertEqual(val.company, "Apple")
        self.assertEqual(val.financial_year, 2024)
        self.assertEqual(val.document_year, 2024)
        self.assertEqual(val.metric_name, "revenue")
        self.assertIn("383,285", val.raw_token)
        self.assertEqual(val.raw_value, 383285.0)
        self.assertEqual(val.unit, "million")
        self.assertEqual(val.normalized_usd, 383285000000.0)
        self.assertEqual(val.source_file, "Apple_2024_10k.pdf")
        self.assertEqual(val.page, 45)
        self.assertEqual(val.chunk_id, "chunk_apple_prov")
        self.assertEqual(val.section, "Item 8. Financial Statements")

    def test_11_company_isolation(self):
        """Validates N (Company preservation and isolation)."""
        item_a = EvidenceItem(
            chunk_id="chunk_apple",
            company="Apple",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Financial Statements",
            pages=[45],
            text="Total net sales: $383,285 million in 2024",
            source_file="Apple_2024_10k.pdf"
        )
        item_m = EvidenceItem(
            chunk_id="chunk_msft",
            company="Microsoft",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Financial Statements",
            pages=[62],
            text="Total revenue: $245,122 million in 2024",
            source_file="Microsoft_2024_10k.pdf"
        )

        pack = EvidencePack(
            query="Apple and Microsoft revenue 2024",
            parsed_query={},
            filters={},
            evidence=[item_a, item_m],
            evidence_count=2,
            has_evidence=True
        )

        # Target Apple only
        resp_a = FinancialMetricExtractor.extract_from_evidence_pack(
            evidence_pack=pack,
            metric=FinancialMetricType.REVENUE,
            company="Apple",
            target_year=2024
        )
        self.assertEqual(resp_a.primary_value.company, "Apple")
        self.assertEqual(resp_a.primary_value.raw_value, 383285.0)

        # Target Microsoft only
        resp_m = FinancialMetricExtractor.extract_from_evidence_pack(
            evidence_pack=pack,
            metric=FinancialMetricType.REVENUE,
            company="Microsoft",
            target_year=2024
        )
        self.assertEqual(resp_m.primary_value.company, "Microsoft")
        self.assertEqual(resp_m.primary_value.raw_value, 245122.0)

    def test_12_unresolved_unit_handling(self):
        """Validates O (Unresolved unit handling - never silently guesses a unit)."""
        text = "Total net sales was 383,285 in 2024."
        item = EvidenceItem(
            chunk_id="chunk_unres",
            company="Apple",
            document_year=2024,
            financial_year=2024,
            section="Item 7. MD&A",
            pages=[30],
            text=text,
            source_file="Apple_2024_10k.pdf"
        )

        resp = FinancialMetricExtractor.extract_from_evidence_items(
            items=[item],
            metric=FinancialMetricType.REVENUE,
            target_year=2024
        )
        self.assertEqual(resp.status, "success")
        val = resp.primary_value
        self.assertEqual(val.raw_value, 383285.0)
        self.assertEqual(val.unit, "unresolved")
        self.assertFalse(val.is_unit_resolved)
        self.assertIsNone(val.normalized_usd)


if __name__ == "__main__":
    unittest.main()
