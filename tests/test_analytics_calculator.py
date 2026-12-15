"""
Unit Tests for Stage 6 Phase 2: Deterministic Financial Analytics Calculator
===========================================================================
Validates:
  - Absolute Change: ΔV = V_current - V_previous
  - YoY Growth: ((V_current - V_previous) / abs(V_previous)) * 100
      * positive -> positive
      * negative -> negative (loss reduction & expansion)
      * negative -> positive (turnaround)
      * positive -> negative (downturn)
      * zero base (ZeroDivisionError)
  - Gross Margin: (Gross Profit / Revenue) * 100
  - Operating Margin: (Operating Income / Revenue) * 100
  - Net Margin: (Net Income / Revenue) * 100
  - Near-zero revenue guard on margin calculations (ZeroDivisionError)
  - CAGR: ((V_end / V_start) ** (1/n) - 1) * 100
  - CAGR non-positive guards (val_start <= 0 or val_end <= 0 -> ValueError)
  - Incompatible unit safety and unresolved unit refusal
  - Provenance and operands preservation in CalculationRecord
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from analytics.normalizer import FinancialNumberNormalizer, NormalizedNumber
from analytics.calculator import DeterministicAnalyticsCalculator, CalculationRecord


class TestFinancialAnalyticsCalculator(unittest.TestCase):
    """Test suite for DeterministicAnalyticsCalculator."""

    def test_01_absolute_change(self):
        # Alphabet Revenue: 307,394 to 352,583 ($ million)
        rec = DeterministicAnalyticsCalculator.calculate_absolute_change(
            val_prior=307394.0,
            val_current=352583.0,
            year_prior=2023,
            year_current=2024,
            unit_label="$ millions"
        )
        self.assertEqual(rec.calculation_type, "absolute_change")
        self.assertEqual(rec.result_value, 45189.0)
        self.assertEqual(rec.result_unit, "$ millions")
        self.assertEqual(rec.operands["FY_2023"], 307394.0)
        self.assertEqual(rec.operands["FY_2024"], 352583.0)
        self.assertIn("45,189.00", rec.formatted_explanation)

        # Negative change
        rec_neg = DeterministicAnalyticsCalculator.calculate_absolute_change(
            val_prior=100.0,
            val_current=75.0,
            year_prior=2023,
            year_current=2024
        )
        self.assertEqual(rec_neg.result_value, -25.0)

    def test_02_yoy_positive_to_positive(self):
        # 100 -> 120 (+20%)
        rec = DeterministicAnalyticsCalculator.calculate_yoy_growth(
            val_prior=100.0,
            val_current=120.0,
            year_prior=2023,
            year_current=2024
        )
        self.assertEqual(rec.calculation_type, "yoy_growth")
        self.assertEqual(rec.result_value, 20.0)
        self.assertEqual(rec.result_unit, "%")
        self.assertIn("+20.00%", rec.formatted_explanation)
        self.assertIn("increase", rec.formatted_explanation.lower())

        # 100 -> 80 (-20%)
        rec_dec = DeterministicAnalyticsCalculator.calculate_yoy_growth(
            val_prior=100.0,
            val_current=80.0,
            year_prior=2023,
            year_current=2024
        )
        self.assertEqual(rec_dec.result_value, -20.0)
        self.assertIn("decrease", rec_dec.formatted_explanation.lower())

    def test_03_yoy_negative_to_negative(self):
        # Loss reduction (improvement): -100 -> -80 (+20% change)
        rec_red = DeterministicAnalyticsCalculator.calculate_yoy_growth(
            val_prior=-100.0,
            val_current=-80.0,
            year_prior=2023,
            year_current=2024
        )
        self.assertEqual(rec_red.result_value, 20.0)
        self.assertIn("reduction in net loss", rec_red.context_notes[0].lower())
        self.assertIn("+20.00%", rec_red.formatted_explanation)

        # Loss expansion (deterioration): -100 -> -150 (-50% change)
        rec_exp = DeterministicAnalyticsCalculator.calculate_yoy_growth(
            val_prior=-100.0,
            val_current=-150.0,
            year_prior=2023,
            year_current=2024
        )
        self.assertEqual(rec_exp.result_value, -50.0)
        self.assertIn("expansion in net loss", rec_exp.context_notes[0].lower())
        self.assertIn("-50.00%", rec_exp.formatted_explanation)

    def test_04_yoy_negative_to_positive_turnaround(self):
        # -100 -> +50 (+150% turnaround)
        rec = DeterministicAnalyticsCalculator.calculate_yoy_growth(
            val_prior=-100.0,
            val_current=50.0,
            year_prior=2023,
            year_current=2024
        )
        self.assertEqual(rec.result_value, 150.0)
        self.assertIn("turnaround", rec.formatted_explanation.lower())
        self.assertIn("+150.00%", rec.formatted_explanation)
        self.assertTrue(any("net loss" in note and "net profit" in note for note in rec.context_notes))

    def test_05_yoy_positive_to_negative_downturn(self):
        # +100 -> -50 (-150% downturn)
        rec = DeterministicAnalyticsCalculator.calculate_yoy_growth(
            val_prior=100.0,
            val_current=-50.0,
            year_prior=2023,
            year_current=2024
        )
        self.assertEqual(rec.result_value, -150.0)
        self.assertIn("downturn", rec.formatted_explanation.lower())
        self.assertIn("-150.00%", rec.formatted_explanation)
        self.assertTrue(any("downturn" in note.lower() for note in rec.context_notes))

    def test_06_yoy_zero_base_raises(self):
        # Prior base = 0 must raise ZeroDivisionError
        with self.assertRaises(ZeroDivisionError):
            DeterministicAnalyticsCalculator.calculate_yoy_growth(
                val_prior=0.0,
                val_current=100.0,
                year_prior=2023,
                year_current=2024
            )

    def test_07_margins(self):
        # Gross Margin: 170,782 / 383,285 * 100 = 44.56%
        gm = DeterministicAnalyticsCalculator.calculate_gross_margin(
            gross_profit=170782.0,
            revenue=383285.0,
            year=2024
        )
        self.assertEqual(gm.calculation_type, "margin")
        self.assertEqual(gm.result_value, 44.56)
        self.assertEqual(gm.result_unit, "%")
        self.assertEqual(gm.operands["numerator"], 170782.0)
        self.assertEqual(gm.operands["revenue"], 383285.0)

        # Operating Margin: 114,301 / 383,285 * 100 = 29.82%
        om = DeterministicAnalyticsCalculator.calculate_operating_margin(
            operating_income=114301.0,
            revenue=383285.0,
            year=2024
        )
        self.assertEqual(om.result_value, 29.82)
        self.assertIn("Operating Margin", om.formatted_explanation)

        # Net Margin: 96,995 / 383,285 * 100 = 25.31%
        nm = DeterministicAnalyticsCalculator.calculate_net_margin(
            net_income=96995.0,
            revenue=383285.0,
            year=2024
        )
        self.assertEqual(nm.result_value, 25.31)
        self.assertIn("Net Profit Margin", nm.formatted_explanation)

    def test_08_margin_near_zero_revenue_raises(self):
        with self.assertRaises(ZeroDivisionError):
            DeterministicAnalyticsCalculator.calculate_gross_margin(
                gross_profit=500.0,
                revenue=0.0
            )

        with self.assertRaises(ZeroDivisionError):
            DeterministicAnalyticsCalculator.calculate_operating_margin(
                operating_income=500.0,
                revenue=1e-12
            )

    def test_09_cagr(self):
        # 3-year CAGR: 100 to 200 from 2021 to 2024
        # (200 / 100) ** (1/3) - 1 = 2 ** 0.33333 - 1 = 0.259921 -> 25.99%
        cagr = DeterministicAnalyticsCalculator.calculate_cagr(
            val_start=100.0,
            val_end=200.0,
            year_start=2021,
            year_end=2024
        )
        self.assertEqual(cagr.calculation_type, "cagr")
        self.assertEqual(cagr.result_value, 25.99)
        self.assertEqual(cagr.result_unit, "%")
        self.assertEqual(cagr.operands["FY_2021"], 100.0)
        self.assertEqual(cagr.operands["FY_2024"], 200.0)

    def test_10_cagr_non_positive_guards(self):
        # Initial value negative
        with self.assertRaises(ValueError):
            DeterministicAnalyticsCalculator.calculate_cagr(-50.0, 100.0, 2021, 2024)

        # Initial value zero
        with self.assertRaises(ValueError):
            DeterministicAnalyticsCalculator.calculate_cagr(0.0, 100.0, 2021, 2024)

        # Ending value negative
        with self.assertRaises(ValueError):
            DeterministicAnalyticsCalculator.calculate_cagr(100.0, -50.0, 2021, 2024)

        # Ending value zero
        with self.assertRaises(ValueError):
            DeterministicAnalyticsCalculator.calculate_cagr(100.0, 0.0, 2021, 2024)

        # Invalid year span (n <= 0)
        with self.assertRaises(ValueError):
            DeterministicAnalyticsCalculator.calculate_cagr(100.0, 200.0, 2024, 2021)
        with self.assertRaises(ValueError):
            DeterministicAnalyticsCalculator.calculate_cagr(100.0, 200.0, 2024, 2024)

    def test_11_normalized_calculations_with_unit_alignment(self):
        # Prior: $500 million, Current: $1.2 billion
        num_prior = FinancialNumberNormalizer.normalize_token("$500 million")
        num_current = FinancialNumberNormalizer.normalize_token("$1.2 billion")

        prov = {"company": "Apple", "source_file": "Apple_2024_10k.pdf", "page": 45}

        yoy = DeterministicAnalyticsCalculator.calculate_yoy_growth_from_normalized(
            norm_prior=num_prior,
            norm_current=num_current,
            year_prior=2023,
            year_current=2024,
            provenance=prov
        )
        # 500M to 1200M: ((1200 - 500) / 500) * 100 = 140.0%
        self.assertEqual(yoy.result_value, 140.0)
        self.assertEqual(yoy.provenance, prov)

        diff = DeterministicAnalyticsCalculator.calculate_absolute_change_from_normalized(
            norm_prior=num_prior,
            norm_current=num_current,
            year_prior=2023,
            year_current=2024,
            provenance=prov
        )
        self.assertEqual(diff.result_value, 700.0)
        self.assertEqual(diff.result_unit, "$ million")
        self.assertEqual(diff.provenance, prov)

    def test_12_incompatible_or_unresolved_normalized_refusal(self):
        num_unresolved = FinancialNumberNormalizer.normalize_token("1,500")
        num_valid = FinancialNumberNormalizer.normalize_token("$2,000 million")
        num_pct = FinancialNumberNormalizer.normalize_token("18.5%")

        # Refuse unresolved unit
        with self.assertRaises(ValueError):
            DeterministicAnalyticsCalculator.calculate_yoy_growth_from_normalized(
                num_unresolved, num_valid, 2023, 2024
            )

        # Refuse percentage vs currency
        with self.assertRaises(ValueError):
            DeterministicAnalyticsCalculator.calculate_yoy_growth_from_normalized(
                num_pct, num_valid, 2023, 2024
            )

        # Refuse margin with percentage as revenue
        with self.assertRaises(ValueError):
            DeterministicAnalyticsCalculator.calculate_margin_from_normalized(
                num_valid, num_pct, margin_name="Gross Margin"
            )

    def test_13_calculation_record_serialization(self):
        rec = DeterministicAnalyticsCalculator.calculate_yoy_growth(
            val_prior=100.0,
            val_current=125.0,
            year_prior=2023,
            year_current=2024
        )
        d = rec.to_dict()
        self.assertIsInstance(d, dict)
        self.assertEqual(d["calculation_type"], "yoy_growth")
        self.assertEqual(d["result_value"], 25.0)
        self.assertEqual(d["result_unit"], "%")
        self.assertEqual(d["operands"], {"FY_2023": 100.0, "FY_2024": 125.0})


if __name__ == "__main__":
    unittest.main()
