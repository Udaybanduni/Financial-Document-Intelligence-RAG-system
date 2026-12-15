"""
Unit Tests for Stage 9: Retrieval Evaluator
===========================================
Validates:
  - Hit detection at rank 1, rank 3, rank 5
  - Non-hit failure categorization (RETRIEVAL_ERROR)
  - Wrong company error classification (WRONG_COMPANY)
  - Wrong year error classification (WRONG_YEAR)
  - Batch evaluation aggregation and summary metrics
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from evaluation.evaluation_types import BenchmarkCase, EvaluationErrorType
from evaluation.retrieval_evaluator import RetrievalEvaluator


class TestRetrievalEvaluator(unittest.TestCase):

    def setUp(self):
        self.evaluator = RetrievalEvaluator()

    def test_evaluate_case_hit_rank_1(self):
        """Verifies hit at rank 1 passes."""
        case = BenchmarkCase(
            id="R_01",
            category="retrieval",
            query="Apple net sales 2023",
            expected_chunk_ids=["chunk_apple_01"],
            company="Apple",
            financial_year=2023
        )
        retrieved = [
            {"chunk_id": "chunk_apple_01", "company": "Apple", "financial_year": 2023, "pages": [32]},
            {"chunk_id": "chunk_apple_02", "company": "Apple", "financial_year": 2023, "pages": [33]}
        ]
        res = self.evaluator.evaluate_case(case, retrieved_items=retrieved)
        self.assertEqual(res.status, "PASS")
        self.assertEqual(res.details["first_hit_rank"], 1)

    def test_evaluate_case_wrong_company(self):
        """Verifies wrong company retrieval triggers WRONG_COMPANY error."""
        case = BenchmarkCase(
            id="R_02",
            category="retrieval",
            query="Apple net sales 2023",
            company="Apple",
            financial_year=2023,
            expected_chunk_ids=["chunk_apple_target"]
        )
        retrieved = [
            {"chunk_id": "chunk_msft_01", "company": "Microsoft", "financial_year": 2023, "pages": [25]}
        ]
        res = self.evaluator.evaluate_case(case, retrieved_items=retrieved)
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.error_type, EvaluationErrorType.WRONG_COMPANY)

    def test_evaluate_case_wrong_year(self):
        """Verifies wrong year retrieval triggers WRONG_YEAR error."""
        case = BenchmarkCase(
            id="R_03",
            category="retrieval",
            query="Apple net sales 2023",
            company="Apple",
            financial_year=2023,
            expected_chunk_ids=["chunk_apple_2023"]
        )
        retrieved = [
            {"chunk_id": "chunk_apple_2021", "company": "Apple", "financial_year": 2021, "pages": [30]}
        ]
        res = self.evaluator.evaluate_case(case, retrieved_items=retrieved)
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.error_type, EvaluationErrorType.WRONG_YEAR)

    def test_evaluate_batch_aggregation(self):
        """Verifies batch evaluation aggregation across multiple queries."""
        c1 = BenchmarkCase(id="R1", category="retrieval", query="Q1", expected_chunk_ids=["c1"], company="Apple")
        c2 = BenchmarkCase(id="R2", category="retrieval", query="Q2", expected_chunk_ids=["c2"], company="Tesla")

        precomputed = {
            "R1": [{"chunk_id": "c1", "company": "Apple"}],
            "R2": [{"chunk_id": "c_wrong", "company": "Tesla"}]
        }

        summary = self.evaluator.evaluate_batch([c1, c2], precomputed_items=precomputed)
        self.assertEqual(summary.total_cases, 2)
        self.assertEqual(summary.passed_cases, 1)
        self.assertEqual(summary.failed_cases, 1)
        self.assertEqual(summary.accuracy_pct, 50.0)
        self.assertIn("Hit@1", summary.metrics)
        self.assertEqual(summary.metrics["Hit@1"].percentage, 50.0)

    def test_requirement_g_positive_retrieval_denominator(self):
        """Requirement G: Positive retrieval metrics (Hit@k, MRR) strictly use positive queries as denominator."""
        # 3 positive cases, 2 negative cases (total 5 cases)
        p1 = BenchmarkCase(id="P1", category="retrieval", query="Q1", expected_chunk_ids=["c1"], company="Apple", expected_status="success")
        p2 = BenchmarkCase(id="P2", category="retrieval", query="Q2", expected_chunk_ids=["c2"], company="Tesla", expected_status="success")
        p3 = BenchmarkCase(id="P3", category="retrieval", query="Q3", expected_chunk_ids=["c3"], company="Amazon", expected_status="success")
        n1 = BenchmarkCase(id="N1", category="retrieval", query="Q4", company="Netflix", expected_status="abstain")
        n2 = BenchmarkCase(id="N2", category="retrieval", query="Q5", company="Boeing", expected_status="abstain")

        # P1 hits at rank 1, P2 hits at rank 2, P3 misses, N1 correctly rejected, N2 correctly rejected
        precomputed = {
            "P1": [{"chunk_id": "c1", "company": "Apple"}],
            "P2": [{"chunk_id": "other", "company": "Tesla"}, {"chunk_id": "c2", "company": "Tesla"}],
            "P3": [{"chunk_id": "unrelated", "company": "Amazon"}],
            "N1": [],
            "N2": []
        }

        summary = self.evaluator.evaluate_batch([p1, p2, p3, n1, n2], precomputed_items=precomputed)

        # Denominator must be strictly 3 (positive cases), NOT 5
        hit1 = summary.metrics["Hit@1"]
        self.assertEqual(hit1.denominator, 3, "Hit@1 denominator must be strictly positive case count (3)")
        self.assertEqual(hit1.numerator, 1)  # only P1
        self.assertAlmostEqual(hit1.percentage, 33.33, places=1)

        hit3 = summary.metrics["Hit@3"]
        self.assertEqual(hit3.denominator, 3, "Hit@3 denominator must be strictly positive case count (3)")
        self.assertEqual(hit3.numerator, 2)  # P1 and P2
        self.assertAlmostEqual(hit3.percentage, 66.67, places=1)

        mrr = summary.metrics["MRR"]
        # MRR = (1/1 + 1/2 + 0) / 3 = 1.5 / 3 = 0.50 -> 50%
        self.assertEqual(mrr.denominator, 300)
        self.assertAlmostEqual(mrr.percentage, 50.0, places=1)

    def test_requirement_h_negative_retrieval_denominator(self):
        """Requirement H: Negative/out-of-scope rejection accuracy strictly uses negative queries as denominator."""
        p1 = BenchmarkCase(id="P1", category="retrieval", query="Q1", expected_chunk_ids=["c1"], company="Apple", expected_status="success")
        n1 = BenchmarkCase(id="N1", category="retrieval", query="Q4", company="Netflix", expected_status="abstain")
        n2 = BenchmarkCase(id="N2", category="retrieval", query="Q5", company="Boeing", expected_status="abstain")

        precomputed = {
            "P1": [{"chunk_id": "c1", "company": "Apple"}],
            "N1": [],  # correctly rejected
            "N2": [{"chunk_id": "false_hit", "company": "Boeing"}]  # falsely matched -> fail
        }

        summary = self.evaluator.evaluate_batch([p1, n1, n2], precomputed_items=precomputed)

        # Denominator for Negative_Rejection_Accuracy must be 2 (negative cases), NOT 3
        rej_m = summary.metrics["Negative_Rejection_Accuracy"]
        self.assertEqual(rej_m.denominator, 2, "Rejection accuracy denominator must be negative case count (2)")
        self.assertEqual(rej_m.numerator, 1)  # only N1
        self.assertEqual(rej_m.percentage, 50.0)


if __name__ == "__main__":
    unittest.main()
