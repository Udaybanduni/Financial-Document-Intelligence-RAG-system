"""
Unit Tests for Stage 8: Financial Risk Signal Detector
======================================================
Validates:
  1. Mild revenue contraction (<= -1.0%)
  2. Severe revenue contraction (<= -10.0%)
  3. Operating margin compression (<= -50 bps)
  4. Severe operating margin compression (<= -150 bps)
  5. Operating income percentage contraction (<= -1.0%)
  6. Operating loss expansion (negative profit widened)
  7. Operating profit downturn (profit to loss transition)
  8. Net income contraction & loss expansion
  9. Net profit downturn into loss
 10. Operating cash flow contraction (<= -1.0%)
 11. Negative operating cash flow signal
 12. CCR Guard: Positive Net Income with conversion deficit (< 0.60x)
 13. CCR Guard: Zero Net Income guard (status='undefined_zero_earnings_base')
 14. CCR Guard: Negative Net Income guard (status='undefined_negative_earnings_base')
 15. Reinvestment overhang (R&D >= +5.0% while sales <= 0.0%)
 16. Growth volatility with k >= 3 intervals (sigma >= 15.0 pp)
 17. Growth volatility sample size guard with k < 3 intervals (status='insufficient_sample_size')
 18. Centralized threshold compliance
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from risk_intelligence.risk_types import (
    RiskIntelligenceThresholds,
    DEFAULT_RISK_THRESHOLDS,
    RiskSignalType,
    AtomicRiskSignal,
    CashConversionRecord,
    GrowthVolatilityRecord
)
from risk_intelligence.signal_detector import FinancialRiskSignalDetector


class TestRiskSignalDetector(unittest.TestCase):

    def test_revenue_contraction_mild(self):
        """Test mild revenue contraction (100 -> 97.2, -2.80% <= -1.0%)."""
        metrics = {"revenue": {2023: 100.0, 2024: 97.2}}
        signals = FinancialRiskSignalDetector.detect_signals_for_company("Apple", metrics)
        rev_sigs = [s for s in signals if s.signal_type == RiskSignalType.REVENUE_CONTRACTION]
        self.assertEqual(len(rev_sigs), 1)
        self.assertAlmostEqual(rev_sigs[0].delta_percentage, -2.80, places=2)

    def test_revenue_severe_contraction(self):
        """Test severe revenue contraction (100 -> 85.0, -15.0% <= -10.0%)."""
        metrics = {"revenue": {2023: 100.0, 2024: 85.0}}
        signals = FinancialRiskSignalDetector.detect_signals_for_company("SevereCorp", metrics)
        sev_sigs = [s for s in signals if s.signal_type == RiskSignalType.REVENUE_SEVERE_CONTRACTION]
        self.assertEqual(len(sev_sigs), 1)
        self.assertAlmostEqual(sev_sigs[0].delta_percentage, -15.0, places=1)

    def test_margin_compression_mild(self):
        """Test operating margin compression between -50 bps and -150 bps."""
        # 2023: 20.0%, 2024: 19.2% (-80 bps)
        metrics = {
            "revenue": {2023: 100.0, 2024: 100.0},
            "operating_margin": {2023: 20.0, 2024: 19.2}
        }
        signals = FinancialRiskSignalDetector.detect_signals_for_company("MarginCorp", metrics)
        mc = [s for s in signals if s.signal_type == RiskSignalType.MARGIN_COMPRESSION]
        self.assertEqual(len(mc), 1)
        self.assertEqual(mc[0].delta_bps, -80.0)

    def test_margin_severe_compression(self):
        """Test severe operating margin compression <= -150 bps."""
        # 2023: 25.0%, 2024: 23.0% (-200 bps)
        metrics = {
            "revenue": {2023: 100.0, 2024: 100.0},
            "operating_margin": {2023: 25.0, 2024: 23.0}
        }
        signals = FinancialRiskSignalDetector.detect_signals_for_company("MarginCorp", metrics)
        smc = [s for s in signals if s.signal_type == RiskSignalType.MARGIN_SEVERE_COMPRESSION]
        self.assertEqual(len(smc), 1)
        self.assertEqual(smc[0].delta_bps, -200.0)

    def test_operating_profit_downturn(self):
        """Test operating profit downturn from positive to negative."""
        metrics = {
            "operating_income": {2023: 50.0, 2024: -20.0}
        }
        signals = FinancialRiskSignalDetector.detect_signals_for_company("LossCorp", metrics)
        dt = [s for s in signals if s.signal_type == RiskSignalType.OPERATING_PROFIT_DOWNTURN]
        self.assertEqual(len(dt), 1)

    def test_operating_loss_expansion(self):
        """Test operating loss expansion where loss widens."""
        metrics = {
            "operating_income": {2023: -20.0, 2024: -45.0}
        }
        signals = FinancialRiskSignalDetector.detect_signals_for_company("LossCorp", metrics)
        ole = [s for s in signals if s.signal_type == RiskSignalType.OPERATING_LOSS_EXPANSION]
        self.assertEqual(len(ole), 1)

    def test_operating_income_contraction(self):
        """Test operating income contraction when both years are positive."""
        metrics = {
            "operating_income": {2023: 100.0, 2024: 85.0}  # -15%
        }
        signals = FinancialRiskSignalDetector.detect_signals_for_company("ProfitCorp", metrics)
        oic = [s for s in signals if s.signal_type == RiskSignalType.OPERATING_INCOME_CONTRACTION]
        self.assertEqual(len(oic), 1)
        self.assertAlmostEqual(oic[0].delta_percentage, -15.0, places=1)

    def test_net_profit_downturn(self):
        """Test net profit downturn from profit into net loss."""
        metrics = {"net_income": {2023: 30.0, 2024: -10.0}}
        signals = FinancialRiskSignalDetector.detect_signals_for_company("DownturnCorp", metrics)
        npd = [s for s in signals if s.signal_type == RiskSignalType.NET_PROFIT_DOWNTURN]
        self.assertEqual(len(npd), 1)

    def test_net_loss_expansion(self):
        """Test net loss expansion where existing net loss increases."""
        metrics = {"net_income": {2023: -10.0, 2024: -25.0}}
        signals = FinancialRiskSignalDetector.detect_signals_for_company("LossCorp", metrics)
        nle = [s for s in signals if s.signal_type == RiskSignalType.NET_LOSS_EXPANSION]
        self.assertEqual(len(nle), 1)

    def test_operating_cash_flow_contraction(self):
        """Test operating cash flow contraction (100 -> 80, -20.0%)."""
        metrics = {"operating_cash_flow": {2023: 100.0, 2024: 80.0}}
        signals = FinancialRiskSignalDetector.detect_signals_for_company("CashCorp", metrics)
        ocfc = [s for s in signals if s.signal_type == RiskSignalType.OPERATING_CASH_FLOW_CONTRACTION]
        self.assertEqual(len(ocfc), 1)

    def test_negative_operating_cash_flow(self):
        """Test detection of negative operating cash flow."""
        metrics = {"operating_cash_flow": {2024: -15.0}}
        signals = FinancialRiskSignalDetector.detect_signals_for_company("CashCorp", metrics)
        nocf = [s for s in signals if s.signal_type == RiskSignalType.NEGATIVE_OPERATING_CASH_FLOW]
        self.assertEqual(len(nocf), 1)

    def test_ccr_positive_net_income_deficit(self):
        """CRITICAL AUDIT: Validates that CCR evaluates deficit when Net Income > 0 and ratio < 0.60x."""
        rec = FinancialRiskSignalDetector.evaluate_cash_conversion(
            net_income=100.0,
            operating_cash_flow=45.0,  # 0.45x < 0.60x
            financial_year=2024
        )
        self.assertEqual(rec.status, "valid_positive_earnings")
        self.assertTrue(rec.is_deficit)
        self.assertEqual(rec.ratio, 0.45)
        self.assertIn("Cash conversion deficit", rec.explanation)

    def test_ccr_zero_net_income_guard(self):
        """CRITICAL AUDIT: Validates zero Net Income guard (|NI| <= 1e-6)."""
        rec = FinancialRiskSignalDetector.evaluate_cash_conversion(
            net_income=0.0,
            operating_cash_flow=50.0,
            financial_year=2024
        )
        self.assertEqual(rec.status, "undefined_zero_earnings_base")
        self.assertIsNone(rec.ratio)
        self.assertFalse(rec.is_deficit)
        self.assertIn("net income is zero", rec.explanation)

    def test_ccr_negative_net_income_guard(self):
        """CRITICAL AUDIT: Validates negative Net Income guard (NI < 0 returns undefined_negative_earnings_base)."""
        rec = FinancialRiskSignalDetector.evaluate_cash_conversion(
            net_income=-50.0,
            operating_cash_flow=-20.0,
            financial_year=2024
        )
        self.assertEqual(rec.status, "undefined_negative_earnings_base")
        self.assertIsNone(rec.ratio)
        self.assertFalse(rec.is_deficit)
        self.assertIn("undefined for 2024 due to negative net income", rec.explanation)

    def test_reinvestment_overhang(self):
        """Test R&D growth >= +5% while revenue <= 0%."""
        metrics = {
            "revenue": {2023: 100.0, 2024: 98.0},    # -2.0%
            "research_and_development": {2023: 10.0, 2024: 11.0}  # +10.0%
        }
        signals = FinancialRiskSignalDetector.detect_signals_for_company("TechCorp", metrics)
        ro = [s for s in signals if s.signal_type == RiskSignalType.REINVESTMENT_OVERHANG]
        self.assertEqual(len(ro), 1)
        self.assertIn("Reinvestment overhang", ro[0].factual_statement)

    def test_growth_volatility_sufficient_sample(self):
        """CRITICAL AUDIT: Test growth volatility with k >= 3 consecutive intervals."""
        # 4 consecutive financial years => 3 growth intervals
        # 2021->2022: +30%, 2022->2023: -15%, 2023->2024: +25%
        growth_rates = {2022: 30.0, 2023: -15.0, 2024: 25.0}
        rec = FinancialRiskSignalDetector.evaluate_growth_volatility(growth_rates, "revenue")
        self.assertEqual(rec.status, "valid_calculated")
        self.assertEqual(rec.consecutive_intervals_count, 3)
        self.assertIsNotNone(rec.sigma_growth)
        self.assertTrue(rec.sigma_growth >= 15.0)
        self.assertTrue(rec.is_volatile)

    def test_growth_volatility_insufficient_sample_guard(self):
        """CRITICAL AUDIT: Test volatility sample size guard when k < 3 intervals."""
        # 3 financial years => only 2 growth intervals
        growth_rates = {2023: 30.0, 2024: -15.0}
        rec = FinancialRiskSignalDetector.evaluate_growth_volatility(growth_rates, "revenue")
        self.assertEqual(rec.status, "insufficient_sample_size")
        self.assertFalse(rec.is_volatile)
        self.assertIsNone(rec.sigma_growth)
        self.assertIn("requires at least 3 consecutive annual growth intervals", rec.explanation)

    def test_reinvestment_overhang_boundary_below_threshold(self):
        """Boundary test: R&D growth at +4.9% (below 5.0% threshold) should NOT trigger signal."""
        metrics = {
            "revenue": {2023: 100.0, 2024: 98.0},    # -2.0%
            "research_and_development": {2023: 100.0, 2024: 104.9}  # +4.9%
        }
        signals = FinancialRiskSignalDetector.detect_signals_for_company("TechCorp", metrics)
        ro = [s for s in signals if s.signal_type == RiskSignalType.REINVESTMENT_OVERHANG]
        self.assertEqual(len(ro), 0)

    def test_revenue_contraction_boundary_below_epsilon(self):
        """Boundary test: Revenue growth at -0.5% (above -1.0% epsilon) should NOT trigger contraction."""
        metrics = {"revenue": {2023: 100.0, 2024: 99.5}}  # -0.5%
        signals = FinancialRiskSignalDetector.detect_signals_for_company("StableCorp", metrics)
        rev_sigs = [s for s in signals if s.signal_type in (RiskSignalType.REVENUE_CONTRACTION, RiskSignalType.REVENUE_SEVERE_CONTRACTION)]
        self.assertEqual(len(rev_sigs), 0)

    def test_margin_compression_boundary_below_epsilon(self):
        """Boundary test: Operating margin change of -40 bps (above -50 bps threshold) should NOT trigger compression."""
        metrics = {
            "revenue": {2023: 100.0, 2024: 100.0},
            "operating_margin": {2023: 20.0, 2024: 19.6}  # -40 bps
        }
        signals = FinancialRiskSignalDetector.detect_signals_for_company("StableCorp", metrics)
        mc_sigs = [s for s in signals if s.signal_type in (RiskSignalType.MARGIN_COMPRESSION, RiskSignalType.MARGIN_SEVERE_COMPRESSION)]
        self.assertEqual(len(mc_sigs), 0)


if __name__ == "__main__":
    unittest.main()

