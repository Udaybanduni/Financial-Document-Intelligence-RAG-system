"""
Unit Tests for Stage 9: Analytics Evaluator
===========================================
Validates:
  - Calculation correctness within floating-point tolerance
  - Numerical mismatch failure (NUMERICAL_ERROR)
  - Unit mismatch failure (UNIT_ERROR)
  - Refusal correctness when exceptions or guard states occur
  - Refusal failure when calculation unexpectedly succeeds (ABSTENTION_ERROR)
  - Batch summary and metric aggregation
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from evaluation.evaluation_types import BenchmarkCase, EvaluationErrorType
from evaluation.analytics_evaluator import AnalyticsEvaluator


class TestAnalyticsEvaluator(unittest.TestCase):

    def setUp(self):
        self.evaluator = AnalyticsEvaluator()

    def test_evaluate_yoy_calculation_pass(self):
        """Verifies calculation matching within tolerance passes."""
        case = BenchmarkCase(
            id="AN_01",
            category="analytics",
            query="Calculate YoY",
            expected_status="success",
            expected_value=-2.80,
            expected_unit="%"
        )
        record = {
            "result_value": -2.803,  # within 5% tolerance
            "result_unit": "%",
            "calculation_type": "yoy_growth"
        }
        res = self.evaluator.evaluate_case(case, actual_record=record)
        self.assertEqual(res.status, "PASS")

    def test_evaluate_calculation_mismatch_fails(self):
        """Verifies value outside tolerance fails with NUMERICAL_ERROR."""
        case = BenchmarkCase(
            id="AN_02",
            category="analytics",
            query="Calculate YoY",
            expected_status="success",
            expected_value=10.0,
            expected_unit="%"
        )
        record = {
            "result_value": 5.0,  # 5.0 vs 10.0
            "result_unit": "%"
        }
        res = self.evaluator.evaluate_case(case, actual_record=record)
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.error_type, EvaluationErrorType.NUMERICAL_ERROR)

    def test_evaluate_unit_mismatch_fails(self):
        """Verifies unit mismatch fails with UNIT_ERROR."""
        case = BenchmarkCase(
            id="AN_03",
            category="analytics",
            query="Calculate margin",
            expected_status="success",
            expected_value=25.0,
            expected_unit="%"
        )
        record = {
            "result_value": 25.0,
            "result_unit": "USD millions"  # wrong unit
        }
        res = self.evaluator.evaluate_case(case, actual_record=record)
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.error_type, EvaluationErrorType.UNIT_ERROR)

    def test_evaluate_expected_refusal_with_exception_passes(self):
        """Verifies expected refusal passes when an exception was raised."""
        case = BenchmarkCase(
            id="AN_04",
            category="analytics",
            query="Calculate YoY with zero base",
            expected_status="refusal"
        )
        exc = ValueError("Cannot calculate YoY with zero prior value")
        res = self.evaluator.evaluate_case(case, raised_exception=exc)
        self.assertEqual(res.status, "PASS")

    def test_evaluate_expected_refusal_failed_when_calculated(self):
        """Verifies failure when refusal was expected but calculation was produced."""
        case = BenchmarkCase(
            id="AN_05",
            category="analytics",
            query="Calculate YoY with zero base",
            expected_status="refusal"
        )
        record = {"result_value": 100.0, "result_unit": "%"}
        res = self.evaluator.evaluate_case(case, actual_record=record)
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.error_type, EvaluationErrorType.ABSTENTION_ERROR)

    def test_evaluate_batch_analytics_summary(self):
        """Verifies batch analytics evaluation summary."""
        c1 = BenchmarkCase(id="A1", category="analytics", query="Q1", expected_value=10.0, expected_unit="%")
        c2 = BenchmarkCase(id="A2", category="analytics", query="Q2", expected_status="refusal")

        records = {"A1": {"result_value": 10.0, "result_unit": "%"}}
        exceptions = {"A2": ValueError("Zero base")}

        summary = self.evaluator.evaluate_batch([c1, c2], precomputed_records=records, precomputed_exceptions=exceptions)
        self.assertEqual(summary.total_cases, 2)
        self.assertEqual(summary.passed_cases, 2)
        self.assertEqual(summary.accuracy_pct, 100.0)
        self.assertIn("Calculation_Correctness", summary.metrics)
        self.assertIn("Refusal_Correctness", summary.metrics)

    def test_raw_financial_value_strictness(self):
        """Verifies strict 1e-4 tolerance on raw financial values and rejection of material differences."""
        case = BenchmarkCase(
            id="AN_RAW_01",
            category="analytics",
            query="Net sales",
            expected_value=383285.0,
            expected_unit="USD million"
        )
        # Small float noise passes
        pass_res = self.evaluator.evaluate_case(case, actual_record={"result_value": 383285.00005, "result_unit": "USD million"})
        self.assertEqual(pass_res.status, "PASS")

        # Off by 1.0 (material integer difference, even if <0.001%) MUST fail
        fail_res = self.evaluator.evaluate_case(case, actual_record={"result_value": 383286.0, "result_unit": "USD million"})
        self.assertEqual(fail_res.status, "FAIL")
        self.assertEqual(fail_res.error_type, EvaluationErrorType.NUMERICAL_ERROR)

    def test_percentage_margin_tolerance(self):
        """Verifies margin percentage tolerance (0.05 pp) permits 5 bps float noise but rejects material deviation."""
        case = BenchmarkCase(
            id="AN_PCT_01",
            category="analytics",
            query="Gross margin",
            expected_value=30.29,
            expected_unit="%",
            expected_calculation="gross_margin"
        )
        # 30.291% vs 30.29% (0.001 pp diff) passes
        pass_res = self.evaluator.evaluate_case(case, actual_record={"result_value": 30.291, "result_unit": "%", "calculation_type": "gross_margin"})
        self.assertEqual(pass_res.status, "PASS")

        # 30.36% vs 30.29% (0.07 pp diff) fails
        fail_res = self.evaluator.evaluate_case(case, actual_record={"result_value": 30.36, "result_unit": "%", "calculation_type": "gross_margin"})
        self.assertEqual(fail_res.status, "FAIL")
        self.assertEqual(fail_res.error_type, EvaluationErrorType.NUMERICAL_ERROR)

    def test_derived_calculation_fixed_epsilon(self):
        """Verifies derived calculation (YoY) uses fixed epsilon (0.05) rather than % of financial value."""
        case = BenchmarkCase(
            id="AN_YOY_01",
            category="analytics",
            query="YoY Growth",
            expected_value=12.50,
            expected_unit="%",
            expected_calculation="yoy_growth"
        )
        pass_res = self.evaluator.evaluate_case(case, actual_record={"result_value": 12.52, "result_unit": "%", "calculation_type": "yoy_growth"})
        self.assertEqual(pass_res.status, "PASS")

        fail_res = self.evaluator.evaluate_case(case, actual_record={"result_value": 12.60, "result_unit": "%", "calculation_type": "yoy_growth"})
        self.assertEqual(fail_res.status, "FAIL")


if __name__ == "__main__":
    unittest.main()
