"""
Unit Tests for Stage 5 Phase 8: Deterministic Financial Calculations
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from rag.calculator import FinancialCalculator, CalculationResult


class TestFinancialCalculator(unittest.TestCase):
    """Test suite for deterministic arithmetic and token parsing."""

    def test_01_percentage_increase(self):
        # 2023 revenue = 383,285; 2024 revenue = 391,035
        res = FinancialCalculator.percentage_change(
            old_val=383285.0,
            new_val=391035.0,
            label_old="FY2023",
            label_new="FY2024"
        )
        self.assertEqual(res.calculation_type, "percentage_change")
        self.assertEqual(res.result_value, 2.02)
        self.assertEqual(res.unit, "%")
        self.assertIn("increase of 2.02%", res.formatted_explanation)

    def test_02_percentage_decrease(self):
        res = FinancialCalculator.percentage_change(
            old_val=100.0,
            new_val=80.0,
            label_old="2022",
            label_new="2023"
        )
        self.assertEqual(res.result_value, -20.0)
        self.assertIn("decrease of 20.00%", res.formatted_explanation)

    def test_03_zero_division_guard(self):
        with self.assertRaises(ZeroDivisionError):
            FinancialCalculator.percentage_change(0.0, 100.0)

    def test_04_absolute_difference(self):
        res = FinancialCalculator.absolute_difference(
            val1=200000.0,
            val2=250000.0,
            label1="2023",
            label2="2024",
            unit="$ millions"
        )
        self.assertEqual(res.result_value, 50000.0)
        self.assertIn("250,000.00 - 200,000.00 = +50,000.00", res.formatted_explanation)

    def test_05_extract_numbers_from_financial_text(self):
        text = "Net sales were $383,285 in 2023, with R&D of $(29,915) million, and growth of 15.5%."
        extracted = FinancialCalculator.extract_numbers_with_context(text)
        vals = [e[0] for e in extracted]
        self.assertIn(383285.0, vals)
        self.assertIn(-29915.0, vals)
        self.assertIn(15.5, vals)


if __name__ == "__main__":
    unittest.main()
