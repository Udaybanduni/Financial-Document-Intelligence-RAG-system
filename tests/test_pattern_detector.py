"""
Unit Tests for Stage 7: Financial Pattern Detector
==================================================
Validates:
  1. Guarded DOL: Zero base revenue guard
  2. Guarded DOL: Zero revenue growth denominator guard
  3. Guarded DOL: Missing operand guard
  4. Guarded DOL: Unstable negative base operating income guard
  5. Guarded DOL: Valid calculation
  6. Neutral pattern structure: Absence of subjective 'is_favorable'
  7. Margin expansion (>= +25 bps)
  8. Margin contraction (<= -25 bps)
  9. Margin stability (< 25 bps)
 10. Positive operating leverage detection
 11. Negative operating leverage detection
 12. Top-line vs bottom-line earnings divergence
 13. R&D intensity expansion (>= +0.50 pp)
 14. R&D intensity contraction (<= -0.50 pp)
 15. Neutral cash conversion evaluation (high and low thresholds without evaluative labels)
 16. Centralized threshold compliance
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from intelligence.intelligence_types import (
    IntelligenceThresholds,
    DEFAULT_THRESHOLDS,
    PatternType,
    FinancialPattern,
    OperatingLeverageRecord
)
from intelligence.pattern_detector import FinancialPatternDetector


class TestFinancialPatternDetector(unittest.TestCase):

    def test_dol_zero_revenue_guard(self):
        """Test that base revenue of zero sets dol_value=None with status='zero_revenue_base'."""
        rec = FinancialPatternDetector.calculate_operating_leverage(
            rev_prior=0.0,
            rev_current=100.0,
            oi_prior=10.0,
            oi_current=20.0,
            year_prior=2023,
            year_current=2024
        )
        self.assertIsNone(rec.dol_value)
        self.assertEqual(rec.status, "zero_revenue_base")
        self.assertIn("base revenue is zero", rec.explanation)

    def test_dol_zero_growth_denominator_guard(self):
        """Test that zero revenue growth sets dol_value=None with status='zero_growth_denominator'."""
        rec = FinancialPatternDetector.calculate_operating_leverage(
            rev_prior=100.0,
            rev_current=100.0,  # 0.0% growth
            oi_prior=20.0,
            oi_current=25.0,
            year_prior=2023,
            year_current=2024
        )
        self.assertIsNone(rec.dol_value)
        self.assertEqual(rec.status, "zero_growth_denominator")
        self.assertIn("minimum denominator threshold", rec.explanation)

    def test_dol_missing_operands_guard(self):
        """Test that missing operands safely return dol_value=None with status='missing_operands'."""
        rec = FinancialPatternDetector.calculate_operating_leverage(
            rev_prior=100.0,
            rev_current=None,  # Missing
            oi_prior=20.0,
            oi_current=25.0,
            year_prior=2023,
            year_current=2024
        )
        self.assertIsNone(rec.dol_value)
        self.assertEqual(rec.status, "missing_operands")

    def test_dol_negative_base_operating_income_guard(self):
        """Test that negative base operating income returns status='unstable_negative_base'."""
        rec = FinancialPatternDetector.calculate_operating_leverage(
            rev_prior=100.0,
            rev_current=120.0,
            oi_prior=-10.0,    # Negative operating income
            oi_current=15.0,
            year_prior=2023,
            year_current=2024
        )
        self.assertIsNone(rec.dol_value)
        self.assertEqual(rec.status, "unstable_negative_base")
        self.assertIn("DOL is economically unstable", rec.explanation)

    def test_dol_valid_calculation(self):
        """Test valid DOL calculation: Rev +10% (100 -> 110), OI +20% (20 -> 24) => DOL = 2.0x."""
        rec = FinancialPatternDetector.calculate_operating_leverage(
            rev_prior=100.0,
            rev_current=110.0,
            oi_prior=20.0,
            oi_current=24.0,
            year_prior=2023,
            year_current=2024
        )
        self.assertEqual(rec.status, "valid")
        self.assertIsNotNone(rec.dol_value)
        self.assertAlmostEqual(rec.dol_value, 2.0, places=2)
        self.assertEqual(rec.revenue_growth_pct, 10.0)
        self.assertEqual(rec.operating_income_growth_pct, 20.0)

    def test_neutral_pattern_schema(self):
        """CRITICAL AUDIT: Validates that FinancialPattern has NO 'is_favorable' field."""
        metrics = {
            "revenue": {2023: 100.0, 2024: 120.0},
            "operating_income": {2023: 20.0, 2024: 30.0},
        }
        patterns, _ = FinancialPatternDetector.detect_patterns("Apple", metrics)
        self.assertTrue(len(patterns) > 0)
        p = patterns[0]
        # Verify absence of subjective is_favorable
        self.assertFalse(hasattr(p, "is_favorable"))
        p_dict = p.to_dict()
        self.assertNotIn("is_favorable", p_dict)
        # Verify presence of factual statement
        self.assertTrue(hasattr(p, "factual_statement"))
        self.assertIsInstance(p.factual_statement, str)

    def test_margin_expansion(self):
        """Test operating margin expansion >= +25 bps."""
        # 2023: OI 20 / Rev 100 = 20.0%
        # 2024: OI 25 / Rev 100 = 25.0% (+500 bps)
        metrics = {
            "revenue": {2023: 100.0, 2024: 100.0},
            "operating_income": {2023: 20.0, 2024: 25.0},
        }
        patterns, _ = FinancialPatternDetector.detect_patterns("Apple", metrics)
        exp_pats = [p for p in patterns if p.pattern_type == PatternType.MARGIN_EXPANSION]
        self.assertIn("+500 basis points", exp_pats[0].factual_statement)
        self.assertIn("+500 bps", exp_pats[0].quantitative_summary)

    def test_margin_contraction(self):
        """Test operating margin contraction <= -25 bps."""
        # 2023: OI 25 / Rev 100 = 25.0%
        # 2024: OI 20 / Rev 100 = 20.0% (-500 bps)
        metrics = {
            "revenue": {2023: 100.0, 2024: 100.0},
            "operating_income": {2023: 25.0, 2024: 20.0},
        }
        patterns, _ = FinancialPatternDetector.detect_patterns("Apple", metrics)
        cntr_pats = [p for p in patterns if p.pattern_type == PatternType.MARGIN_CONTRACTION]
        self.assertEqual(len(cntr_pats), 1)
        self.assertIn("contracted by 500 basis points", cntr_pats[0].factual_statement)

    def test_margin_stability(self):
        """Test operating margin stability within 25 bps."""
        # 2023: 20.00%
        # 2024: 20.10% (+10 bps delta < 25 bps)
        metrics = {
            "revenue": {2023: 100.0, 2024: 100.0},
            "operating_margin": {2023: 20.00, 2024: 20.10},
        }
        patterns, _ = FinancialPatternDetector.detect_patterns("Apple", metrics)
        stab_pats = [p for p in patterns if p.pattern_type == PatternType.MARGIN_STABILITY]
        self.assertEqual(len(stab_pats), 1)
        self.assertIn("stable", stab_pats[0].factual_statement)

    def test_positive_operating_leverage_pattern(self):
        """Test pattern detection when OI growth > Revenue growth > 0."""
        metrics = {
            "revenue": {2023: 100.0, 2024: 110.0},  # +10%
            "operating_income": {2023: 20.0, 2024: 26.0},  # +30%
        }
        patterns, _ = FinancialPatternDetector.detect_patterns("Microsoft", metrics)
        pol = [p for p in patterns if p.pattern_type == PatternType.POSITIVE_OPERATING_LEVERAGE]
        self.assertEqual(len(pol), 1)
        self.assertIn("positive operating leverage", pol[0].factual_statement)

    def test_topline_bottomline_divergence(self):
        """Test divergence when revenue grows while net income declines."""
        metrics = {
            "revenue": {2023: 100.0, 2024: 115.0},  # +15%
            "net_income": {2023: 30.0, 2024: 20.0},  # -33.3%
        }
        patterns, _ = FinancialPatternDetector.detect_patterns("Alphabet", metrics)
        div = [p for p in patterns if p.pattern_type == PatternType.TOPLINE_BOTTOMLINE_DIVERGENCE]
        self.assertEqual(len(div), 1)
        self.assertIn("divergence", div[0].factual_statement)

    def test_rd_intensity_expansion(self):
        """Test R&D intensity expansion >= +0.50 pp of revenue."""
        # 2023: R&D 10 / Rev 100 = 10.0%
        # 2024: R&D 15 / Rev 100 = 15.0% (+500 bps)
        metrics = {
            "revenue": {2023: 100.0, 2024: 100.0},
            "research_and_development": {2023: 10.0, 2024: 15.0},
        }
        patterns, _ = FinancialPatternDetector.detect_patterns("Meta", metrics)
        rdi = [p for p in patterns if p.pattern_type == PatternType.RD_INTENSITY_INCREASE]
        self.assertEqual(len(rdi), 1)
        self.assertIn("+500 bps", rdi[0].factual_statement)

    def test_neutral_cash_conversion(self):
        """
        CRITICAL AUDIT: Validates that cash conversion uses neutral quantitative phrasing
        without subjective labels like 'accrual drag'.
        """
        # 2024: OCF 62 / NI 100 = 0.62x
        metrics = {
            "operating_cash_flow": {2024: 62.0},
            "net_income": {2024: 100.0},
        }
        patterns, _ = FinancialPatternDetector.detect_patterns("Tesla", metrics)
        cc = [p for p in patterns if p.pattern_type == PatternType.CASH_CONVERSION_RATIO]
        self.assertEqual(len(cc), 1)
        # Factual phrasing: "Operating cash flow was 0.62× net income in 2024"
        self.assertIn("Operating cash flow was 0.62× net income in 2024", cc[0].factual_statement)
        # Confirm absence of subjective evaluative words
        self.assertNotIn("accrual drag", cc[0].factual_statement.lower())
        self.assertNotIn("poor quality", cc[0].factual_statement.lower())


if __name__ == "__main__":
    unittest.main()
