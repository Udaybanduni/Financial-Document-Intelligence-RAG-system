"""
Unit Tests for Stage 6 Phase 4: Multi-Company Financial Comparator
==================================================================
Validates:
  A. Apple vs Microsoft revenue comparison
  B. Multi-year Apple vs Microsoft comparison
  C. Unit normalization across million/billion
  D. Company isolation
  E. Missing company handling
  F. Missing metric/year for one company
  G. Different document_year vs financial_year
  H. Growth comparison (YoY and absolute change)
  I. CAGR comparison
  J. Incompatible units safety
  K. Unresolved units safety
  L. Provenance preservation
  M. Single-company input rejection/handling
  N. Multiple-company comparison with different available years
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
from analytics.multi_company import (
    MultiCompanyComparator,
    MultiCompanyComparisonResult,
    CompanyMetricSeries
)


class TestMultiCompanyAnalytics(unittest.TestCase):
    """Test suite for MultiCompanyComparator."""

    def test_01_apple_vs_microsoft_revenue_comparison(self):
        """Validates A (Apple vs Microsoft single-year revenue comparison)."""
        apple_item = EvidenceItem(
            chunk_id="chunk_a_2024",
            company="Apple",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Financial Statements",
            pages=[45],
            text="Total net sales: $383,285 million in 2024",
            source_file="Apple_2024_10k.pdf"
        )
        msft_item = EvidenceItem(
            chunk_id="chunk_m_2024",
            company="Microsoft",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Financial Statements",
            pages=[62],
            text="Total revenue: $245,122 million in 2024",
            source_file="Microsoft_2024_10k.pdf"
        )

        result = MultiCompanyComparator.compare(
            companies=["Apple", "Microsoft"],
            metric=FinancialMetricType.REVENUE,
            unified_evidence=[apple_item, msft_item],
            years=[2024]
        )

        self.assertEqual(result.metric, "revenue")
        self.assertEqual(result.common_unit, "$ million")
        self.assertEqual(len(result.comparison_table), 1)

        row = result.comparison_table[0]
        self.assertEqual(row["financial_year"], 2024)
        self.assertEqual(row["Apple"], 383285.0)
        self.assertEqual(row["Microsoft"], 245122.0)
        self.assertEqual(row["difference"], 138163.0)
        self.assertEqual(row["ratio"], 1.56)

    def test_02_multi_year_apple_vs_microsoft_comparison(self):
        """Validates B (Multi-year comparison) and H (Growth comparison)."""
        apple_table = (
            "(In millions)\n"
            "Years Ended September 30,                2024       2023\n"
            "Total net sales                      $ 383,285  $ 394,328\n"
        )
        msft_table = (
            "(In millions)\n"
            "Years Ended June 30,                     2024       2023\n"
            "Total revenue                        $ 245,122  $ 211,915\n"
        )
        apple_item = EvidenceItem(
            chunk_id="chunk_a_multi",
            company="Apple",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Consolidated Statements of Operations",
            pages=[45],
            text=apple_table,
            source_file="Apple_2024_10k.pdf"
        )
        msft_item = EvidenceItem(
            chunk_id="chunk_m_multi",
            company="Microsoft",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Consolidated Statements of Income",
            pages=[62],
            text=msft_table,
            source_file="Microsoft_2024_10k.pdf"
        )

        result = MultiCompanyComparator.compare(
            companies=["Apple", "Microsoft"],
            metric=FinancialMetricType.REVENUE,
            unified_evidence=[apple_item, msft_item]
        )

        self.assertEqual(result.target_years, [2023, 2024])
        self.assertEqual(len(result.comparison_table), 2)

        # Growth calculations must be present for both companies
        apple_calcs = result.company_series["Apple"].calculations
        msft_calcs = result.company_series["Microsoft"].calculations

        self.assertTrue(any(c.calculation_type == "yoy_growth" for c in apple_calcs))
        self.assertTrue(any(c.calculation_type == "yoy_growth" for c in msft_calcs))

        # Apple YoY: (383,285 - 394,328) / 394,328 * 100 = -2.80%
        apple_yoy = next(c for c in apple_calcs if c.calculation_type == "yoy_growth")
        self.assertEqual(apple_yoy.result_value, -2.80)

        # Microsoft YoY: (245,122 - 211,915) / 211,915 * 100 = +15.67%
        msft_yoy = next(c for c in msft_calcs if c.calculation_type == "yoy_growth")
        self.assertEqual(msft_yoy.result_value, 15.67)

    def test_03_unit_normalization_across_million_and_billion(self):
        """Validates C (Unit normalization across million and billion scales)."""
        co_a_item = EvidenceItem(
            chunk_id="chunk_a_b",
            company="Amazon",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Financial Statements",
            pages=[50],
            text="Total net sales: $120.5 billion in 2024",
            source_file="Amazon_2024_10k.pdf"
        )
        co_b_item = EvidenceItem(
            chunk_id="chunk_b_m",
            company="Tesla",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Financial Statements",
            pages=[60],
            text="Total revenues: $95,000 million in 2024",
            source_file="tesla_2024.pdf"
        )

        result = MultiCompanyComparator.compare(
            companies=["Amazon", "Tesla"],
            metric=FinancialMetricType.REVENUE,
            unified_evidence=[co_a_item, co_b_item],
            years=[2024]
        )

        row = result.comparison_table[0]
        # $120.5B normalized to $120,500M
        self.assertEqual(row["Amazon"], 120500.0)
        self.assertEqual(row["Tesla"], 95000.0)
        self.assertEqual(row["difference"], 25500.0)
        self.assertEqual(result.common_unit, "$ million")

    def test_04_company_isolation(self):
        """Validates D (Strict company isolation - no cross-contamination)."""
        item_a = EvidenceItem(
            chunk_id="chunk_a",
            company="Apple",
            document_year=2024,
            financial_year=2024,
            section="Item 8",
            pages=[45],
            text="Revenues: $383,285 million in 2024",
            source_file="Apple_2024_10k.pdf"
        )
        item_m = EvidenceItem(
            chunk_id="chunk_m",
            company="Microsoft",
            document_year=2024,
            financial_year=2024,
            section="Item 8",
            pages=[62],
            text="Revenues: $245,122 million in 2024",
            source_file="Microsoft_2024_10k.pdf"
        )

        result = MultiCompanyComparator.compare(
            companies=["Apple", "Microsoft"],
            metric=FinancialMetricType.REVENUE,
            unified_evidence=[item_a, item_m],
            years=[2024]
        )

        apple_series = result.company_series["Apple"]
        msft_series = result.company_series["Microsoft"]

        self.assertEqual(apple_series.values_by_year[2024].company, "Apple")
        self.assertEqual(apple_series.values_by_year[2024].raw_value, 383285.0)

        self.assertEqual(msft_series.values_by_year[2024].company, "Microsoft")
        self.assertEqual(msft_series.values_by_year[2024].raw_value, 245122.0)

    def test_05_missing_company(self):
        """Validates E (Missing company returns structured missing state)."""
        item_a = EvidenceItem(
            chunk_id="chunk_a",
            company="Apple",
            document_year=2024,
            financial_year=2024,
            section="Item 8",
            pages=[45],
            text="Revenues: $383,285 million in 2024",
            source_file="Apple_2024_10k.pdf"
        )
        item_m = EvidenceItem(
            chunk_id="chunk_m",
            company="Microsoft",
            document_year=2024,
            financial_year=2024,
            section="Item 8",
            pages=[62],
            text="Revenues: $245,122 million in 2024",
            source_file="Microsoft_2024_10k.pdf"
        )

        # Request Tesla as well, but provide no evidence for Tesla
        result = MultiCompanyComparator.compare(
            companies=["Apple", "Microsoft", "Tesla"],
            metric=FinancialMetricType.REVENUE,
            unified_evidence=[item_a, item_m],
            years=[2024]
        )

        self.assertIn("Tesla", result.missing_evidence)
        self.assertIn("No evidence", result.missing_evidence["Tesla"].reason)
        row = result.comparison_table[0]
        self.assertEqual(row["Apple"], 383285.0)
        self.assertEqual(row["Microsoft"], 245122.0)
        self.assertIsNone(row["Tesla"])

    def test_06_missing_metric_or_year_for_one_company(self):
        """Validates F (Missing metric/year for one company does not substitute or guess)."""
        apple_table = (
            "(In millions)\n"
            "Years Ended September 30,                2024       2023\n"
            "Total net sales                      $ 383,285  $ 394,328\n"
        )
        msft_single = "Total revenue: $245,122 million in 2024"

        item_a = EvidenceItem(
            chunk_id="chunk_a",
            company="Apple",
            document_year=2024,
            financial_year=2024,
            section="Item 8",
            pages=[45],
            text=apple_table,
            source_file="Apple_2024_10k.pdf"
        )
        item_m = EvidenceItem(
            chunk_id="chunk_m",
            company="Microsoft",
            document_year=2024,
            financial_year=2024,
            section="Item 8",
            pages=[62],
            text=msft_single,
            source_file="Microsoft_2024_10k.pdf"
        )

        result = MultiCompanyComparator.compare(
            companies=["Apple", "Microsoft"],
            metric=FinancialMetricType.REVENUE,
            unified_evidence=[item_a, item_m],
            years=[2023, 2024]
        )

        row_2023 = next(r for r in result.comparison_table if r["financial_year"] == 2023)
        row_2024 = next(r for r in result.comparison_table if r["financial_year"] == 2024)

        self.assertEqual(row_2023["Apple"], 394328.0)
        self.assertIsNone(row_2023["Microsoft"])
        self.assertIsNone(row_2023["difference"])

        self.assertEqual(row_2024["Apple"], 383285.0)
        self.assertEqual(row_2024["Microsoft"], 245122.0)
        self.assertEqual(row_2024["difference"], 138163.0)

    def test_07_different_document_year_vs_financial_year(self):
        """Validates G (Different document_year vs financial_year)."""
        # Apple 10-K is document_year 2025, but reports financial_year 2024
        apple_item = EvidenceItem(
            chunk_id="chunk_a_2025",
            company="Apple",
            document_year=2025,
            financial_year=2024,
            section="Item 8",
            pages=[45],
            text="Revenues: $383,285 million in 2024",
            source_file="Apple_2025_10k.pdf"
        )
        msft_item = EvidenceItem(
            chunk_id="chunk_m_2024",
            company="Microsoft",
            document_year=2024,
            financial_year=2024,
            section="Item 8",
            pages=[62],
            text="Revenues: $245,122 million in 2024",
            source_file="Microsoft_2024_10k.pdf"
        )

        result = MultiCompanyComparator.compare(
            companies=["Apple", "Microsoft"],
            metric=FinancialMetricType.REVENUE,
            unified_evidence=[apple_item, msft_item],
            years=[2024]
        )

        self.assertEqual(result.comparison_table[0]["financial_year"], 2024)
        apple_val = result.company_series["Apple"].values_by_year[2024]
        self.assertEqual(apple_val.document_year, 2025)
        self.assertEqual(apple_val.financial_year, 2024)

    def test_08_growth_comparison(self):
        """Validates H (Growth comparison calculations)."""
        apple_table = (
            "(In millions)\n"
            "Years Ended December 31, 2024 2023\n"
            "Revenues $ 350,000 $ 300,000\n"
        )
        msft_table = (
            "(In millions)\n"
            "Years Ended December 31, 2024 2023\n"
            "Revenues $ 250,000 $ 200,000\n"
        )

        item_a = EvidenceItem(
            chunk_id="ca", company="Apple", document_year=2024, financial_year=2024,
            section="Item 8", pages=[1], text=apple_table, source_file="a.pdf"
        )
        item_m = EvidenceItem(
            chunk_id="cm", company="Microsoft", document_year=2024, financial_year=2024,
            section="Item 8", pages=[1], text=msft_table, source_file="m.pdf"
        )

        result = MultiCompanyComparator.compare(
            companies=["Apple", "Microsoft"],
            metric=FinancialMetricType.REVENUE,
            unified_evidence=[item_a, item_m],
            years=[2023, 2024]
        )

        self.assertEqual(len(result.calculation_records), 4)  # 2 YoY + 2 absolute change

    def test_09_cagr_comparison(self):
        """Validates I (Multi-year CAGR comparison)."""
        table_text = (
            "(In millions)\n"
            "Years Ended December 31, 2024 2023 2022\n"
            "Revenues $ 100 $ 80 $ 50\n"
        )
        item_a = EvidenceItem(
            chunk_id="c1", company="Apple", document_year=2024, financial_year=2024,
            section="Item 8", pages=[1], text=table_text, source_file="a.pdf"
        )
        table_msft = (
            "(In millions)\n"
            "Years Ended December 31, 2024 2023 2022\n"
            "Revenues $ 200 $ 150 $ 100\n"
        )
        item_m = EvidenceItem(
            chunk_id="c2", company="Microsoft", document_year=2024, financial_year=2024,
            section="Item 8", pages=[1], text=table_msft, source_file="m.pdf"
        )

        result = MultiCompanyComparator.compare(
            companies=["Apple", "Microsoft"],
            metric=FinancialMetricType.REVENUE,
            unified_evidence=[item_a, item_m]
        )

        cagr_calcs = [c for c in result.calculation_records if c.calculation_type == "cagr"]
        self.assertEqual(len(cagr_calcs), 2)
        # Apple: 50 to 100 over 2 years: ((100/50)**(1/2) - 1)*100 = 41.42%
        a_cagr = next(c for c in cagr_calcs if "Apple" in c.context_notes[0])
        self.assertEqual(a_cagr.result_value, 41.42)

    def test_10_incompatible_units_raises(self):
        """Validates J (Incompatible units raise ValueError)."""
        item_a = EvidenceItem(
            chunk_id="ca", company="Apple", document_year=2024, financial_year=2024,
            section="Item 7", pages=[1], text="Gross margin was 44.5% in 2024", source_file="a.pdf"
        )
        item_m = EvidenceItem(
            chunk_id="cm", company="Microsoft", document_year=2024, financial_year=2024,
            section="Item 8", pages=[1], text="Revenues were $245,122 million in 2024", source_file="m.pdf"
        )

        with self.assertRaises(ValueError):
            MultiCompanyComparator.compare(
                companies=["Apple", "Microsoft"],
                metric="mixed",
                unified_evidence=[item_a, item_m],
                years=[2024]
            )

    def test_11_unresolved_units_raises(self):
        """Validates K (Unresolved units raise ValueError)."""
        item_a = EvidenceItem(
            chunk_id="ca", company="Apple", document_year=2024, financial_year=2024,
            section="Item 8", pages=[1], text="Net sales was 383,285 in 2024", source_file="a.pdf"
        )
        item_m = EvidenceItem(
            chunk_id="cm", company="Microsoft", document_year=2024, financial_year=2024,
            section="Item 8", pages=[1], text="Revenues were $245,122 million in 2024", source_file="m.pdf"
        )

        with self.assertRaises(ValueError):
            MultiCompanyComparator.compare(
                companies=["Apple", "Microsoft"],
                metric=FinancialMetricType.REVENUE,
                unified_evidence=[item_a, item_m],
                years=[2024]
            )

    def test_12_provenance_preservation(self):
        """Validates L (Complete provenance retention across all companies)."""
        item_a = EvidenceItem(
            chunk_id="chunk_a", company="Apple", document_year=2024, financial_year=2024,
            section="Item 8", pages=[45], text="Revenues: $383,285 million in 2024", source_file="Apple_2024_10k.pdf"
        )
        item_m = EvidenceItem(
            chunk_id="chunk_m", company="Microsoft", document_year=2024, financial_year=2024,
            section="Item 8", pages=[62], text="Revenues: $245,122 million in 2024", source_file="Microsoft_2024_10k.pdf"
        )

        result = MultiCompanyComparator.compare(
            companies=["Apple", "Microsoft"],
            metric=FinancialMetricType.REVENUE,
            unified_evidence=[item_a, item_m],
            years=[2024]
        )

        self.assertEqual(len(result.provenance), 2)
        prov_companies = {p["company"] for p in result.provenance}
        self.assertEqual(prov_companies, {"Apple", "Microsoft"})

    def test_13_single_company_input_rejection(self):
        """Validates M (Single-company input rejection)."""
        item_a = EvidenceItem(
            chunk_id="chunk_a", company="Apple", document_year=2024, financial_year=2024,
            section="Item 8", pages=[45], text="Revenues: $383,285 million in 2024", source_file="a.pdf"
        )

        with self.assertRaises(ValueError):
            MultiCompanyComparator.compare(
                companies=["Apple"],
                metric=FinancialMetricType.REVENUE,
                unified_evidence=[item_a]
            )

        with self.assertRaises(ValueError):
            MultiCompanyComparator.compare(
                companies=["Apple", "Apple"],  # Duplicated single company
                metric=FinancialMetricType.REVENUE,
                unified_evidence=[item_a]
            )

    def test_14_different_available_years(self):
        """Validates N (Multiple-company comparison with different available years)."""
        apple_table = (
            "(In millions)\n"
            "Years Ended September 30,                2024       2023       2022\n"
            "Total net sales                      $ 383,285  $ 394,328  $ 365,817\n"
        )
        msft_table = (
            "(In millions)\n"
            "Years Ended June 30,                     2024       2023\n"
            "Total revenue                        $ 245,122  $ 211,915\n"
        )

        item_a = EvidenceItem(
            chunk_id="ca", company="Apple", document_year=2024, financial_year=2024,
            section="Item 8", pages=[45], text=apple_table, source_file="a.pdf"
        )
        item_m = EvidenceItem(
            chunk_id="cm", company="Microsoft", document_year=2024, financial_year=2024,
            section="Item 8", pages=[62], text=msft_table, source_file="m.pdf"
        )

        result = MultiCompanyComparator.compare(
            companies=["Apple", "Microsoft"],
            metric=FinancialMetricType.REVENUE,
            unified_evidence=[item_a, item_m]
        )

        self.assertEqual(result.target_years, [2022, 2023, 2024])
        self.assertEqual(len(result.comparison_table), 3)

        row_2022 = next(r for r in result.comparison_table if r["financial_year"] == 2022)
        self.assertEqual(row_2022["Apple"], 365817.0)
        self.assertIsNone(row_2022["Microsoft"])


if __name__ == "__main__":
    unittest.main()
