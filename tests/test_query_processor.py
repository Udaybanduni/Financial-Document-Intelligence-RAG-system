"""
Unit Tests for Stage 5 Phase 1: Query Understanding & Processing
"""

import unittest
from src.rag.query_processor import FinancialQueryProcessor, ParsedQuery


class TestQueryProcessor(unittest.TestCase):
    """Unit tests for deterministic financial query parser."""

    def setUp(self):
        self.processor = FinancialQueryProcessor()

    def test_01_apple_revenue_single_year(self):
        query = "What was Apple's total net sales in 2023?"
        parsed = self.processor.parse(query)
        self.assertEqual(parsed.company, "Apple")
        self.assertEqual(parsed.financial_year, 2023)
        self.assertIsNone(parsed.document_year)
        self.assertEqual(parsed.metric, "net sales")
        self.assertIn(parsed.intent, ["numerical_fact", "segment_info"])
        self.assertFalse(parsed.is_comparison)
        self.assertFalse(parsed.requires_calculation)

    def test_02_microsoft_azure_growth_calculation(self):
        query = "What was Microsoft's Azure revenue growth rate in 2024?"
        parsed = self.processor.parse(query)
        self.assertEqual(parsed.company, "Microsoft")
        self.assertEqual(parsed.financial_year, 2024)
        self.assertEqual(parsed.metric, "cloud revenue")
        self.assertEqual(parsed.intent, "calculation")
        self.assertTrue(parsed.requires_calculation)

    def test_03_tesla_risk_factors_item_1a(self):
        query = "According to Tesla Item 1A, what are the battery supply chain risks?"
        parsed = self.processor.parse(query)
        self.assertEqual(parsed.company, "Tesla")
        self.assertEqual(parsed.section, "Item 1A. Risk Factors")
        self.assertEqual(parsed.intent, "risk_analysis")

    def test_04_cross_year_comparison(self):
        query = "Compare Amazon's AWS revenue between 2023 and 2024"
        parsed = self.processor.parse(query)
        self.assertEqual(parsed.company, "Amazon")
        self.assertEqual(parsed.years, [2023, 2024])
        self.assertTrue(parsed.is_comparison)
        self.assertEqual(parsed.intent, "comparison")

    def test_05_document_year_vs_financial_year(self):
        query = "In Alphabet's 2024 Form 10-K, what was Google Services operating income in 2023?"
        parsed = self.processor.parse(query)
        self.assertEqual(parsed.company, "Alphabet")
        self.assertEqual(parsed.document_year, 2024)
        self.assertIn(2023, parsed.years)
        self.assertEqual(parsed.metric, "operating income")

    def test_06_note_specific_query(self):
        query = "Under Note 9 Income Taxes, what was Walmart's effective tax rate?"
        parsed = self.processor.parse(query)
        self.assertEqual(parsed.company, "Walmart")
        self.assertEqual(parsed.section, "Note 9")
        self.assertEqual(parsed.metric, "effective tax rate")

    def test_07_all_11_companies_recognized(self):
        companies = [
            ("What was AAPL total net sales?", "Apple"),
            ("What was MSFT diluted EPS?", "Microsoft"),
            ("What was AMZN cloud revenue?", "Amazon"),
            ("What was NVDA gross margin in FY25?", "Nvidia"),
            ("What risks did TSLA report?", "Tesla"),
            ("What was Google Services revenue?", "Alphabet"),
            ("What was JPMorgan net interest income?", "jpMorgan"),
            ("What was Walmart comparable sales growth?", "Walmart"),
            ("What was Meta Family of Apps revenue?", "Meta"),
            ("What was Coca-Cola organic revenue growth?", "CocaCola"),
            ("What was Berkshire insurance underwriting profit?", "Berkshire")
        ]
        for q, expected in companies:
            parsed = self.processor.parse(q)
            self.assertEqual(parsed.company, expected, f"Failed recognizing {expected} from '{q}'")

    def test_08_empty_or_whitespace_query(self):
        parsed = self.processor.parse("")
        self.assertEqual(parsed.raw_query, "")
        self.assertIsNone(parsed.company)
        self.assertIsNone(parsed.financial_year)


if __name__ == "__main__":
    unittest.main()
