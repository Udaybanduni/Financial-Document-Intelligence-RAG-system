"""
Unit Tests for Stage 6 Phase 1: Financial Number Normalizer
===========================================================
Validates:
  - Currencies with commas and decimals ($352,583.50)
  - Millions and billions extraction and conversion
  - Accounting parentheses as negatives: (765), $(1,234.56)
  - Percentages: 15.5%, -2.1%
  - Per-share amounts (EPS): $3.29 per share, $11.80
  - Unresolved unit state: NEVER silently guesses units when absent
  - Table context unit detection: (in millions), (in billions)
  - Common unit alignment (billions to millions) and incompatibility guards
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from analytics.normalizer import FinancialNumberNormalizer, NormalizedNumber


class TestFinancialNumberNormalizer(unittest.TestCase):
    """Test suite for FinancialNumberNormalizer."""

    def test_01_currency_millions(self):
        norm = FinancialNumberNormalizer.normalize_token("$352,583 million")
        self.assertEqual(norm.raw_value, 352583.0)
        self.assertFalse(norm.is_negative)
        self.assertEqual(norm.unit, "million")
        self.assertTrue(norm.is_unit_resolved)
        self.assertEqual(norm.currency, "USD")
        self.assertEqual(norm.normalized_usd, 352583000000.0)

    def test_02_currency_billions_and_shorthand(self):
        norm1 = FinancialNumberNormalizer.normalize_token("$352.6 billion")
        self.assertEqual(norm1.raw_value, 352.6)
        self.assertEqual(norm1.unit, "billion")
        self.assertEqual(norm1.normalized_usd, 352600000000.0)

        norm2 = FinancialNumberNormalizer.normalize_token("$1.2B")
        self.assertEqual(norm2.raw_value, 1.2)
        self.assertEqual(norm2.unit, "billion")
        self.assertEqual(norm2.normalized_usd, 1200000000.0)

    def test_03_accounting_negative_parentheses(self):
        # Plain accounting negative: (765) with table unit
        norm1 = FinancialNumberNormalizer.normalize_token("(765)", context="Operating loss (in millions)")
        self.assertEqual(norm1.raw_value, -765.0)
        self.assertTrue(norm1.is_negative)
        self.assertEqual(norm1.unit, "million")
        self.assertTrue(norm1.is_unit_resolved)

        # Currency negative: $(1,234.56) million
        norm2 = FinancialNumberNormalizer.normalize_token("$(1,234.56) million")
        self.assertEqual(norm2.raw_value, -1234.56)
        self.assertTrue(norm2.is_negative)
        self.assertEqual(norm2.unit, "million")
        self.assertEqual(norm2.currency, "USD")
        self.assertEqual(norm2.normalized_usd, -1234560000.0)

    def test_04_percentages(self):
        pos_pct = FinancialNumberNormalizer.normalize_token("15.5%")
        self.assertEqual(pos_pct.raw_value, 15.5)
        self.assertEqual(pos_pct.unit, "percentage")
        self.assertTrue(pos_pct.is_unit_resolved)
        self.assertIsNone(pos_pct.normalized_usd)

        neg_pct = FinancialNumberNormalizer.normalize_token("-2.1%")
        self.assertEqual(neg_pct.raw_value, -2.1)
        self.assertTrue(neg_pct.is_negative)
        self.assertEqual(neg_pct.unit, "percentage")

    def test_05_eps_values(self):
        norm1 = FinancialNumberNormalizer.normalize_token("$3.29 per share")
        self.assertEqual(norm1.raw_value, 3.29)
        self.assertEqual(norm1.unit, "usd_per_share")
        self.assertTrue(norm1.is_unit_resolved)

        norm2 = FinancialNumberNormalizer.normalize_token("$11.80", context="diluted EPS was $11.80")
        self.assertEqual(norm2.raw_value, 11.80)
        self.assertEqual(norm2.unit, "usd_per_share")
        self.assertTrue(norm2.is_unit_resolved)

    def test_06_unresolved_unit_handling(self):
        # A standalone number without unit context MUST NOT be guessed
        norm = FinancialNumberNormalizer.normalize_token("1,234")
        self.assertEqual(norm.raw_value, 1234.0)
        self.assertEqual(norm.unit, "unresolved")
        self.assertFalse(norm.is_unit_resolved)
        self.assertIsNone(norm.normalized_usd)
        self.assertIn("Unit unresolved", norm.context_note)

    def test_07_table_unit_detection(self):
        text = "THE COCA-COLA COMPANY AND SUBSIDIARIES (In millions, except per share data)"
        unit = FinancialNumberNormalizer.detect_table_unit(text)
        self.assertEqual(unit, "million")

        text_b = "Management Discussion and Analysis (in billions)"
        unit_b = FinancialNumberNormalizer.detect_table_unit(text_b)
        self.assertEqual(unit_b, "billion")

    def test_08_align_to_common_unit(self):
        # 1.2 billion and 500 million aligned to million
        num_b = FinancialNumberNormalizer.normalize_token("$1.2 billion")
        num_m = FinancialNumberNormalizer.normalize_token("$500 million")

        v1, v2, unit_str = FinancialNumberNormalizer.align_to_common_unit(num_b, num_m, target_unit="million")
        self.assertEqual(v1, 1200.0)
        self.assertEqual(v2, 500.0)
        self.assertEqual(unit_str, "$ million")

    def test_09_align_incompatible_or_unresolved_units_raises(self):
        num_pct = FinancialNumberNormalizer.normalize_token("15%")
        num_curr = FinancialNumberNormalizer.normalize_token("$100 million")
        num_unres = FinancialNumberNormalizer.normalize_token("500")

        # Combining percentage and currency must raise
        with self.assertRaises(ValueError):
            FinancialNumberNormalizer.align_to_common_unit(num_pct, num_curr)

        # Combining unresolved unit must raise
        with self.assertRaises(ValueError):
            FinancialNumberNormalizer.align_to_common_unit(num_curr, num_unres)


if __name__ == "__main__":
    unittest.main()
