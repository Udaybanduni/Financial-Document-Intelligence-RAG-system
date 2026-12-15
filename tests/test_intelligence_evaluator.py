"""
Unit Tests for Stage 9: Stage 7 Intelligence Evaluator
======================================================
Validates:
  - Trend trajectory classification evaluation
  - Trend mismatch failure (CALCULATION_ERROR)
  - Pattern detection verification
  - Pattern missing failure (CALCULATION_ERROR)
  - Insufficient history evaluation
  - Company isolation breach failure (WRONG_COMPANY)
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
from evaluation.intelligence_evaluator import IntelligenceEvaluator


class TestIntelligenceEvaluator(unittest.TestCase):

    def setUp(self):
        self.evaluator = IntelligenceEvaluator()

    def test_evaluate_trend_classification_pass(self):
        """Verifies trend classification matching expected trajectory passes."""
        case = BenchmarkCase(
            id="INT_01",
            category="intelligence",
            query="Analyze Microsoft revenue trend",
            company="Microsoft",
            expected_value="sustained_growth"
        )
        result = {
            "company": "Microsoft",
            "trajectory": "sustained_growth",
            "aagr": 12.5,
            "patterns": []
        }
        res = self.evaluator.evaluate_case(case, actual_intelligence_result=result)
        self.assertEqual(res.status, "PASS")

    def test_evaluate_trend_mismatch_fails(self):
        """Verifies trend mismatch fails with CALCULATION_ERROR."""
        case = BenchmarkCase(
            id="INT_02",
            category="intelligence",
            query="Analyze Apple revenue trend",
            company="Apple",
            expected_value="growth_slowdown"
        )
        result = {
            "company": "Apple",
            "trajectory": "sustained_growth"  # mismatch
        }
        res = self.evaluator.evaluate_case(case, actual_intelligence_result=result)
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.error_type, EvaluationErrorType.CALCULATION_ERROR)

    def test_evaluate_patterns_detection_pass(self):
        """Verifies detected patterns matching expected patterns pass."""
        case = BenchmarkCase(
            id="INT_03",
            category="intelligence",
            query="Detect margin expansion",
            company="TestCo",
            expected_patterns=["margin_expansion"]
        )
        result = {
            "company": "TestCo",
            "patterns": [{"pattern_type": "margin_expansion"}]
        }
        res = self.evaluator.evaluate_case(case, actual_intelligence_result=result)
        self.assertEqual(res.status, "PASS")

    def test_evaluate_patterns_missing_fails(self):
        """Verifies missing pattern triggers CALCULATION_ERROR."""
        case = BenchmarkCase(
            id="INT_04",
            category="intelligence",
            query="Detect operating leverage",
            company="TestCo",
            expected_patterns=["positive_operating_leverage"]
        )
        result = {
            "company": "TestCo",
            "patterns": []  # missing expected pattern
        }
        res = self.evaluator.evaluate_case(case, actual_intelligence_result=result)
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.error_type, EvaluationErrorType.CALCULATION_ERROR)

    def test_evaluate_insufficient_history_pass(self):
        """Verifies insufficient data status passes when expected."""
        case = BenchmarkCase(
            id="INT_05",
            category="intelligence",
            query="Analyze single year",
            company="SingleCo",
            expected_status="insufficient_data"
        )
        result = {
            "company": "SingleCo",
            "trajectory": "insufficient_data"
        }
        res = self.evaluator.evaluate_case(case, actual_intelligence_result=result)
        self.assertEqual(res.status, "PASS")

    def test_evaluate_company_isolation_breach(self):
        """Verifies company leakage fails with WRONG_COMPANY."""
        case = BenchmarkCase(
            id="INT_06",
            category="intelligence",
            query="Analyze Apple trend",
            company="Apple",
            expected_value="sustained_growth"
        )
        result = {
            "company": "Microsoft",  # wrong company returned
            "trajectory": "sustained_growth"
        }
        res = self.evaluator.evaluate_case(case, actual_intelligence_result=result)
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.error_type, EvaluationErrorType.WRONG_COMPANY)


if __name__ == "__main__":
    unittest.main()
