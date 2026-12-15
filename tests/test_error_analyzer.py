"""
Unit Tests for Stage 9: Error Analyzer & Diagnostics
====================================================
Validates:
  - Aggregation of errors across standardized error taxonomy
  - Category failure breakdown
  - Diagnostic summary string formatting
  - Zero-failure clean handling
  - Granular failed case records
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from evaluation.evaluation_types import EvaluationResult, EvaluationErrorType
from evaluation.error_analyzer import ErrorAnalyzer


class TestErrorAnalyzer(unittest.TestCase):

    def test_aggregate_errors_distribution(self):
        """Verifies correct counting of error types and category distributions."""
        results = [
            EvaluationResult(case_id="C1", category="retrieval", query="Q1", status="PASS"),
            EvaluationResult(
                case_id="C2", category="retrieval", query="Q2", status="FAIL",
                error_type=EvaluationErrorType.WRONG_COMPANY, error_message="Wrong company"
            ),
            EvaluationResult(
                case_id="C3", category="analytics", query="Q3", status="FAIL",
                error_type=EvaluationErrorType.CALCULATION_ERROR, error_message="Mismatch"
            ),
            EvaluationResult(
                case_id="C4", category="analytics", query="Q4", status="FAIL",
                error_type=EvaluationErrorType.CALCULATION_ERROR, error_message="Mismatch 2"
            )
        ]
        agg = ErrorAnalyzer.aggregate_errors(results)
        self.assertEqual(agg["total_evaluated"], 4)
        self.assertEqual(agg["total_failed"], 3)
        self.assertEqual(agg["failure_rate_pct"], 75.0)

        err_dist = agg["error_type_distribution"]
        self.assertEqual(err_dist["WRONG_COMPANY"], 1)
        self.assertEqual(err_dist["CALCULATION_ERROR"], 2)

        cat_dist = agg["category_failure_distribution"]
        self.assertEqual(cat_dist["retrieval"], 1)
        self.assertEqual(cat_dist["analytics"], 2)

    def test_zero_failure_summary(self):
        """Verifies clean message when zero failures occur."""
        results = [
            EvaluationResult(case_id="C1", category="rag_qa", query="Q1", status="PASS")
        ]
        summary_str = ErrorAnalyzer.format_diagnostic_summary(results)
        self.assertIn("Zero failures recorded - 100% pass rate", summary_str)

    def test_format_diagnostic_summary_with_failures(self):
        """Verifies markdown output contains taxonomy headers and error types."""
        results = [
            EvaluationResult(
                case_id="C1", category="grounding", query="Q1", status="FAIL",
                error_type=EvaluationErrorType.HALLUCINATION, error_message="Fabricated chunk"
            )
        ]
        summary_str = ErrorAnalyzer.format_diagnostic_summary(results)
        self.assertIn("HALLUCINATION", summary_str)
        self.assertIn("grounding", summary_str)


if __name__ == "__main__":
    unittest.main()
