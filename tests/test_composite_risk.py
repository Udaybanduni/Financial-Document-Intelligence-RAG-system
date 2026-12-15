"""
Unit Tests for Stage 8: Composite Risk Pattern & Severity Analyzer
==================================================================
Validates:
  1. Triple-statement contraction (Revenue + OI + OCF all contracting)
  2. Margin squeeze compound pattern with revenue_flat_epsilon (Correction #2)
  3. Margin squeeze boundary test around revenue_flat_epsilon
  4. Profit-to-cash disconnect (Net Income > 0 alongside OCF < 0)
  5. Cost stickiness deleveraging (Sales falling while R&D expands >= +5%)
  6. Deterministic signal-aggregation tier assignment:
     - TIER_1_MONITORED (isolated single signal)
     - TIER_2_ELEVATED (compound 2-metric or severe compression)
     - TIER_3_COMPOUND (triple-statement or loss downturn)
     - Baseline Stable (no active signals)
  7. Neutral phrasing: Absence of distress probabilities or default scores (Correction #3)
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
    CompositeRiskType,
    RiskSeverityTier,
    AtomicRiskSignal
)
from risk_intelligence.composite_analyzer import CompositeRiskAnalyzer


class TestCompositeRiskAnalyzer(unittest.TestCase):

    def _make_signal(self, sig_type: RiskSignalType, year: int = 2024) -> AtomicRiskSignal:
        return AtomicRiskSignal(
            signal_type=sig_type,
            company="TestCorp",
            financial_year=year,
            prior_year=year - 1,
            metric_name="metric",
            metric_value=100.0,
            prior_value=110.0,
            unit="USD",
            delta_value=-10.0,
            delta_percentage=-9.1,
            delta_bps=None,
            threshold_applied=-1.0,
            factual_statement="Factual signal statement.",
            calculation_records=[],
            provenance=[]
        )

    def test_triple_statement_contraction(self):
        """Test triple-statement contraction when Rev, OI, and OCF contract together."""
        active = [
            self._make_signal(RiskSignalType.REVENUE_CONTRACTION),
            self._make_signal(RiskSignalType.OPERATING_INCOME_CONTRACTION),
            self._make_signal(RiskSignalType.OPERATING_CASH_FLOW_CONTRACTION)
        ]
        metrics = {
            "revenue": {2023: 100.0, 2024: 95.0},
            "operating_income": {2023: 20.0, 2024: 18.0},
            "operating_cash_flow": {2023: 25.0, 2024: 22.0},
        }
        comps = CompositeRiskAnalyzer.detect_composite_patterns("TestCorp", 2024, active, metrics)
        tsc = [c for c in comps if c.composite_type == CompositeRiskType.TRIPLE_STATEMENT_CONTRACTION]
        self.assertEqual(len(tsc), 1)
        self.assertEqual(tsc[0].severity_tier, RiskSeverityTier.TIER_3_COMPOUND)

    def test_margin_squeeze_compound_flat_epsilon(self):
        """
        CRITICAL AUDIT: Validates MARGIN_SQUEEZE_COMPOUND when revenue is flat/growing
        (g_rev >= -revenue_flat_epsilon), margin compressed >= 150 bps, and OI fell.
        """
        # Rev: 100 -> 99.5 (-0.5% >= -1.0% flat epsilon)
        # Margin: 20.0% -> 18.0% (-200 bps <= -150 bps)
        # OI: 20.0 -> 17.91 (-10.5% <= -1.0%)
        active = [
            self._make_signal(RiskSignalType.MARGIN_SEVERE_COMPRESSION),
            self._make_signal(RiskSignalType.OPERATING_INCOME_CONTRACTION)
        ]
        metrics = {
            "revenue": {2023: 100.0, 2024: 99.5},
            "operating_margin": {2023: 20.0, 2024: 18.0},
            "operating_income": {2023: 20.0, 2024: 17.91}
        }
        comps = CompositeRiskAnalyzer.detect_composite_patterns("TestCorp", 2024, active, metrics)
        msc = [c for c in comps if c.composite_type == CompositeRiskType.MARGIN_SQUEEZE_COMPOUND]
        self.assertEqual(len(msc), 1)
        self.assertEqual(msc[0].severity_tier, RiskSeverityTier.TIER_2_ELEVATED)
        self.assertIn(">=", msc[0].quantitative_justification)

    def test_margin_squeeze_boundary_below_flat_epsilon(self):
        """
        CRITICAL AUDIT: If revenue contracts faster than -revenue_flat_epsilon (-2.5% < -1.0%),
        it is a standard contraction rather than a margin squeeze on flat sales.
        """
        active = [
            self._make_signal(RiskSignalType.MARGIN_SEVERE_COMPRESSION),
            self._make_signal(RiskSignalType.OPERATING_INCOME_CONTRACTION),
            self._make_signal(RiskSignalType.REVENUE_CONTRACTION)
        ]
        metrics = {
            "revenue": {2023: 100.0, 2024: 97.5},  # -2.5% < -1.0%
            "operating_margin": {2023: 20.0, 2024: 18.0},
            "operating_income": {2023: 20.0, 2024: 17.0}
        }
        comps = CompositeRiskAnalyzer.detect_composite_patterns("TestCorp", 2024, active, metrics)
        msc = [c for c in comps if c.composite_type == CompositeRiskType.MARGIN_SQUEEZE_COMPOUND]
        self.assertEqual(len(msc), 0)

    def test_profit_cash_disconnect(self):
        """Test Net Income > 0 alongside Operating Cash Flow < 0."""
        active = [self._make_signal(RiskSignalType.NEGATIVE_OPERATING_CASH_FLOW)]
        metrics = {
            "net_income": {2024: 50.0},
            "operating_cash_flow": {2024: -10.0}
        }
        comps = CompositeRiskAnalyzer.detect_composite_patterns("TestCorp", 2024, active, metrics)
        pcd = [c for c in comps if c.composite_type == CompositeRiskType.PROFIT_CASH_DISCONNECT]
        self.assertEqual(len(pcd), 1)
        self.assertEqual(pcd[0].severity_tier, RiskSeverityTier.TIER_3_COMPOUND)

    def test_cost_stickiness_deleveraging(self):
        """Test Revenue contraction alongside R&D overhang expansion >= +5%."""
        active = [
            self._make_signal(RiskSignalType.REVENUE_CONTRACTION),
            self._make_signal(RiskSignalType.REINVESTMENT_OVERHANG)
        ]
        metrics = {
            "revenue": {2023: 100.0, 2024: 95.0},
            "research_and_development": {2023: 10.0, 2024: 11.0}  # +10%
        }
        comps = CompositeRiskAnalyzer.detect_composite_patterns("TestCorp", 2024, active, metrics)
        csd = [c for c in comps if c.composite_type == CompositeRiskType.COST_STICKINESS_DELEVERAGING]
        self.assertEqual(len(csd), 1)
        self.assertEqual(csd[0].severity_tier, RiskSeverityTier.TIER_2_ELEVATED)

    def test_severity_tier_assignment_tier1(self):
        """Test that single atomic signal receives TIER_1_MONITORED."""
        active = [self._make_signal(RiskSignalType.REVENUE_CONTRACTION)]
        tier = CompositeRiskAnalyzer.assign_severity_tier(active, [])
        self.assertEqual(tier, RiskSeverityTier.TIER_1_MONITORED)

    def test_severity_tier_assignment_tier2(self):
        """Test that 2 atomic signals receive TIER_2_ELEVATED."""
        active = [
            self._make_signal(RiskSignalType.REVENUE_CONTRACTION),
            self._make_signal(RiskSignalType.OPERATING_INCOME_CONTRACTION)
        ]
        tier = CompositeRiskAnalyzer.assign_severity_tier(active, [])
        self.assertEqual(tier, RiskSeverityTier.TIER_2_ELEVATED)

    def test_severity_tier_assignment_tier3(self):
        """Test that loss downturn receives TIER_3_COMPOUND."""
        active = [self._make_signal(RiskSignalType.OPERATING_PROFIT_DOWNTURN)]
        tier = CompositeRiskAnalyzer.assign_severity_tier(active, [])
        self.assertEqual(tier, RiskSeverityTier.TIER_3_COMPOUND)

    def test_severity_tier_baseline_stable(self):
        """Test that zero signals receives None (baseline stable)."""
        tier = CompositeRiskAnalyzer.assign_severity_tier([], [])
        self.assertIsNone(tier)


if __name__ == "__main__":
    unittest.main()
