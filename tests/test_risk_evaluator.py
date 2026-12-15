"""
Unit Tests for Stage 9: Stage 8 Risk Intelligence Evaluator
============================================================
Validates:
  - Atomic risk signal detection evaluation
  - Composite pattern evaluation
  - Severity tier matching and mismatch failures
  - CCR Guard evaluations (undefined_zero_earnings_base, undefined_negative_earnings_base)
  - Volatility sample size guard (insufficient_sample_size)
  - Batch summary and metric calculation
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from evaluation.evaluation_types import BenchmarkCase, EvaluationErrorType
from evaluation.risk_evaluator import RiskEvaluator


class TestRiskEvaluator(unittest.TestCase):

    def setUp(self):
        self.evaluator = RiskEvaluator()

    def test_evaluate_atomic_signals_pass(self):
        """Verifies detected atomic signals matching expectations pass."""
        case = BenchmarkCase(
            id="RSK_01",
            category="risk",
            query="Detect revenue contraction",
            company="Apple",
            expected_signals=["revenue_contraction"],
            expected_tier="tier_1_monitored"
        )
        result = {
            "company_profiles": {
                "Apple": {
                    "active_signals": [{"signal_type": "revenue_contraction"}],
                    "composite_patterns": [],
                    "max_severity_tier": "tier_1_monitored"
                }
            }
        }
        res = self.evaluator.evaluate_case(case, actual_risk_result=result)
        self.assertEqual(res.status, "PASS")

    def test_evaluate_atomic_signals_missing_fails(self):
        """Verifies missing signal triggers CALCULATION_ERROR."""
        case = BenchmarkCase(
            id="RSK_02",
            category="risk",
            query="Detect severe revenue contraction",
            company="Apple",
            expected_signals=["revenue_severe_contraction"]
        )
        result = {
            "company_profiles": {
                "Apple": {
                    "active_signals": [{"signal_type": "revenue_contraction"}],  # mild, not severe
                    "composite_patterns": []
                }
            }
        }
        res = self.evaluator.evaluate_case(case, actual_risk_result=result)
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.error_type, EvaluationErrorType.CALCULATION_ERROR)

    def test_evaluate_composite_pattern_pass(self):
        """Verifies composite pattern detection passes."""
        case = BenchmarkCase(
            id="RSK_03",
            category="risk",
            query="Detect triple statement contraction",
            company="Apple",
            expected_patterns=["triple_statement_contraction"],
            expected_tier="tier_3_compound"
        )
        result = {
            "company_profiles": {
                "Apple": {
                    "active_signals": [
                        {"signal_type": "revenue_contraction"},
                        {"signal_type": "operating_income_contraction"},
                        {"signal_type": "operating_cash_flow_contraction"}
                    ],
                    "composite_patterns": [{"composite_type": "triple_statement_contraction"}],
                    "max_severity_tier": "tier_3_compound"
                }
            }
        }
        res = self.evaluator.evaluate_case(case, actual_risk_result=result)
        self.assertEqual(res.status, "PASS")

    def test_evaluate_ccr_zero_guard_pass(self):
        """Verifies CCR zero earnings base guard passes."""
        case = BenchmarkCase(
            id="RSK_04",
            category="risk",
            query="Evaluate CCR with zero net income",
            company="ZeroCo",
            expected_status="undefined_zero_earnings_base"
        )
        result = {
            "cash_conversion_status": "undefined_zero_earnings_base",
            "is_deficit": False
        }
        res = self.evaluator.evaluate_case(case, actual_risk_result=result)
        self.assertEqual(res.status, "PASS")

    def test_evaluate_ccr_negative_guard_pass(self):
        """Verifies CCR negative earnings base guard passes."""
        case = BenchmarkCase(
            id="RSK_05",
            category="risk",
            query="Evaluate CCR with negative net income",
            company="NegCo",
            expected_status="undefined_negative_earnings_base"
        )
        result = {
            "cash_conversion_status": "undefined_negative_earnings_base",
            "is_deficit": False
        }
        res = self.evaluator.evaluate_case(case, actual_risk_result=result)
        self.assertEqual(res.status, "PASS")

    def test_evaluate_volatility_sample_size_guard_pass(self):
        """Verifies volatility sample size guard passes for k < 3."""
        case = BenchmarkCase(
            id="RSK_06",
            category="risk",
            query="Evaluate volatility with 2 intervals",
            company="VolCo",
            expected_status="insufficient_sample_size"
        )
        result = {
            "status": "insufficient_sample_size",
            "is_volatile": False
        }
        res = self.evaluator.evaluate_case(case, actual_risk_result=result)
        self.assertEqual(res.status, "PASS")


if __name__ == "__main__":
    unittest.main()
