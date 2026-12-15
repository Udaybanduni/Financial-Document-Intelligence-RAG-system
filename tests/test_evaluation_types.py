"""
Unit Tests for Stage 9: Evaluation Types & Data Schemas
======================================================
Validates:
  - BenchmarkCase instantiation, serialization, and deserialization
  - EvaluationErrorType taxonomy completeness
  - MetricSummary numerator/denominator/percentage calculation
  - EvaluationResult error handling and dictionary conversion
  - EvaluatorCategorySummary aggregation
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from evaluation.evaluation_types import (
    BenchmarkCase,
    EvaluationErrorType,
    MetricSummary,
    EvaluationResult,
    EvaluatorCategorySummary,
    CentralizedEvaluationTolerances,
    DEFAULT_EVALUATION_TOLERANCES
)


class TestEvaluationTypes(unittest.TestCase):

    def test_benchmark_case_roundtrip(self):
        """Verifies BenchmarkCase creation and from_dict/to_dict serialization."""
        case = BenchmarkCase(
            id="TEST_001",
            category="retrieval",
            query="What was Apple's net sales in 2023?",
            expected_status="success",
            company="Apple",
            financial_year=2023,
            expected_value=383285.0,
            expected_unit="USD million",
            requires_citation=True
        )
        d = case.to_dict()
        self.assertEqual(d["id"], "TEST_001")
        self.assertEqual(d["company"], "Apple")
        self.assertEqual(d["financial_year"], 2023)

        reloaded = BenchmarkCase.from_dict(d)
        self.assertEqual(reloaded.id, case.id)
        self.assertEqual(reloaded.expected_value, 383285.0)

    def test_metric_summary_computes_percentage(self):
        """Verifies MetricSummary correctly computes percentage from numerator and denominator."""
        m = MetricSummary.compute("Hit@5", 27, 30)
        self.assertEqual(m.metric_name, "Hit@5")
        self.assertEqual(m.numerator, 27)
        self.assertEqual(m.denominator, 30)
        self.assertEqual(m.percentage, 90.0)

        # Zero denominator safety
        m_zero = MetricSummary.compute("ZeroTest", 0, 0)
        self.assertEqual(m_zero.percentage, 0.0)

    def test_evaluation_error_types_taxonomy(self):
        """Verifies all mandatory Stage 9 error types are defined."""
        expected_types = [
            "RETRIEVAL_ERROR", "WRONG_COMPANY", "WRONG_YEAR", "WRONG_SECTION",
            "MISSING_EVIDENCE", "AMBIGUOUS_EVIDENCE", "CITATION_ERROR",
            "CITATION_INCOMPLETE", "NUMERICAL_ERROR", "CALCULATION_ERROR",
            "GROUNDING_ERROR", "ABSTENTION_ERROR", "HALLUCINATION",
            "INSUFFICIENT_HISTORY", "UNIT_ERROR", "SYSTEM_ERROR", "TIMEOUT"
        ]
        for t in expected_types:
            self.assertIn(t, EvaluationErrorType.__members__)

    def test_evaluation_result_serialization(self):
        """Verifies EvaluationResult to_dict with and without error_type."""
        pass_res = EvaluationResult(
            case_id="P_001",
            category="analytics",
            query="Calculate YoY",
            status="PASS"
        )
        d_pass = pass_res.to_dict()
        self.assertEqual(d_pass["status"], "PASS")
        self.assertIsNone(d_pass.get("error_type"))

        fail_res = EvaluationResult(
            case_id="F_001",
            category="analytics",
            query="Calculate YoY",
            status="FAIL",
            error_type=EvaluationErrorType.CALCULATION_ERROR,
            error_message="Calculated value mismatch"
        )
        d_fail = fail_res.to_dict()
        self.assertEqual(d_fail["status"], "FAIL")
        self.assertEqual(d_fail["error_type"], "CALCULATION_ERROR")

    def test_evaluator_category_summary(self):
        """Verifies EvaluatorCategorySummary serialization."""
        m = MetricSummary.compute("Hit@1", 20, 25)
        cat_sum = EvaluatorCategorySummary(
            category="retrieval",
            total_cases=25,
            passed_cases=20,
            failed_cases=5,
            accuracy_pct=80.0,
            metrics={"Hit@1": m},
            error_distribution={"RETRIEVAL_ERROR": 5}
        )
        d = cat_sum.to_dict()
        self.assertEqual(d["category"], "retrieval")
        self.assertEqual(d["total_cases"], 25)
        self.assertEqual(d["metrics"]["Hit@1"]["percentage"], 80.0)

    def test_requirement_a_exact_normalized_financial_value(self):
        """Requirement A: Raw normalized financial value exact match passes."""
        expected = 383285.0
        actual = 383285.0
        is_match, diff, tol = DEFAULT_EVALUATION_TOLERANCES.is_value_within_tolerance(
            actual, expected, metric_type="revenue", unit="USD million"
        )
        self.assertTrue(is_match)
        self.assertEqual(diff, 0.0)
        self.assertEqual(tol, 1e-4)

    def test_requirement_b_small_floating_point_difference(self):
        """Requirement B: Small floating-point noise within 1e-4 passes for raw financial value."""
        expected = 383285.0
        actual = 383285.00005  # diff 0.00005 <= 1e-4
        is_match, diff, tol = DEFAULT_EVALUATION_TOLERANCES.is_value_within_tolerance(
            actual, expected, metric_type="revenue", unit="USD million"
        )
        self.assertTrue(is_match)
        self.assertLessEqual(diff, tol)

    def test_requirement_c_material_financial_value_difference(self):
        """Requirement C: Material financial value difference strictly fails (no 5% permissive pass)."""
        expected = 383285.0
        # A 1% or 5% error (e.g. 383286.0 or 384000.0) must FAIL
        actual_slight = 383286.0  # off by 1.0 (only 0.00026% off, but materially different number)
        is_match, diff, tol = DEFAULT_EVALUATION_TOLERANCES.is_value_within_tolerance(
            actual_slight, expected, metric_type="revenue", unit="USD million"
        )
        self.assertFalse(is_match)
        self.assertGreater(diff, tol)

        actual_five_pct = 383285.0 * 1.03  # 3% off, would have passed loose 5%
        is_match_5, _, _ = DEFAULT_EVALUATION_TOLERANCES.is_value_within_tolerance(
            actual_five_pct, expected, metric_type="revenue", unit="USD million"
        )
        self.assertFalse(is_match_5)

    def test_requirement_d_percentage_tolerance(self):
        """Requirement D: Percentage/margin tolerance passes within 5 bps, fails material difference."""
        expected = 30.29
        actual_pass = 30.291  # diff 0.001 <= 0.05 pp
        is_match, diff, tol = DEFAULT_EVALUATION_TOLERANCES.is_value_within_tolerance(
            actual_pass, expected, metric_type="gross_margin", unit="%"
        )
        self.assertTrue(is_match)
        self.assertEqual(tol, 0.05)

        actual_fail = 30.36  # diff 0.07 > 0.05 pp
        is_match_fail, _, _ = DEFAULT_EVALUATION_TOLERANCES.is_value_within_tolerance(
            actual_fail, expected, metric_type="gross_margin", unit="%"
        )
        self.assertFalse(is_match_fail)

    def test_requirement_e_derived_calculation_tolerance(self):
        """Requirement E: Derived calculations (YoY, CAGR) use fixed epsilon, not % of financial base."""
        expected_yoy = -2.80
        actual_pass = -2.82  # diff 0.02 <= 0.05
        is_match, diff, tol = DEFAULT_EVALUATION_TOLERANCES.is_value_within_tolerance(
            actual_pass, expected_yoy, calculation_type="yoy_growth", unit="%"
        )
        self.assertTrue(is_match)
        self.assertEqual(tol, 0.05)

        actual_fail = -2.90  # diff 0.10 > 0.05
        is_match_fail, _, _ = DEFAULT_EVALUATION_TOLERANCES.is_value_within_tolerance(
            actual_fail, expected_yoy, calculation_type="yoy_growth", unit="%"
        )
        self.assertFalse(is_match_fail)

    def test_requirement_f_unit_normalized_value(self):
        """Requirement F: Post-normalization currency scale conversions ($B to $M) allow only 1e-3 float epsilon."""
        expected_conv = 383285.0
        actual_conv_pass = 383285.0004  # diff <= 1e-3
        is_match, diff, tol = DEFAULT_EVALUATION_TOLERANCES.is_value_within_tolerance(
            actual_conv_pass, expected_conv, metric_type="scale_conversion", unit="USD million"
        )
        self.assertTrue(is_match)
        self.assertEqual(tol, 1e-3)

        actual_conv_fail = 383285.005  # diff 0.005 > 1e-3
        is_match_fail, _, _ = DEFAULT_EVALUATION_TOLERANCES.is_value_within_tolerance(
            actual_conv_fail, expected_conv, metric_type="scale_conversion", unit="USD million"
        )
        self.assertFalse(is_match_fail)


if __name__ == "__main__":
    unittest.main()
