"""
Unit Tests for Stage 9: Evaluation Metrics & Statistics
======================================================
Validates:
  - Hit@1, Hit@3, Hit@5
  - MRR calculation
  - Wrong company & wrong year rates
  - Accuracy and Abstention accuracy
  - Citation existence and fabrication rates
  - Latency statistics (mean, median, P95, boundary cases)
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from evaluation.metrics import EvaluationMetrics


class TestEvaluationMetrics(unittest.TestCase):

    def test_calculate_hit_at_k(self):
        """Verifies Hit@k calculation with ranks."""
        # 4 queries: ranks [1, 3, 5, None]
        ranks = [1, 3, 5, None]
        hit1 = EvaluationMetrics.calculate_hit_at_k(ranks, 1)
        self.assertEqual(hit1.numerator, 1)
        self.assertEqual(hit1.denominator, 4)
        self.assertEqual(hit1.percentage, 25.0)

        hit3 = EvaluationMetrics.calculate_hit_at_k(ranks, 3)
        self.assertEqual(hit3.numerator, 2)
        self.assertEqual(hit3.percentage, 50.0)

        hit5 = EvaluationMetrics.calculate_hit_at_k(ranks, 5)
        self.assertEqual(hit5.numerator, 3)
        self.assertEqual(hit5.percentage, 75.0)

    def test_calculate_mrr(self):
        """Verifies MRR: (1/1 + 1/2 + 0) / 3 = (1.0 + 0.5) / 3 = 0.50 -> 50.0%."""
        ranks = [1, 2, None]
        mrr = EvaluationMetrics.calculate_mrr(ranks)
        self.assertAlmostEqual(mrr.percentage, 50.0, places=1)

    def test_calculate_wrong_attribute_rate(self):
        """Verifies calculation of mismatched company or year rates."""
        items = [
            {"expected_company": "Apple", "actual_company": "Apple"},
            {"expected_company": "Apple", "actual_company": "Microsoft"},
            {"expected_company": "Tesla", "actual_company": "Tesla"}
        ]
        wrong_m = EvaluationMetrics.calculate_wrong_attribute_rate(
            items, "expected_company", "actual_company", "Wrong_Company_Rate"
        )
        self.assertEqual(wrong_m.numerator, 1)
        self.assertEqual(wrong_m.denominator, 3)
        self.assertAlmostEqual(wrong_m.percentage, 33.33, places=2)

    def test_calculate_abstention_accuracy(self):
        """Verifies abstention accuracy."""
        abst = EvaluationMetrics.calculate_abstention_accuracy(cases_expected_to_abstain=10, cases_correctly_abstained=9)
        self.assertEqual(abst.numerator, 9)
        self.assertEqual(abst.denominator, 10)
        self.assertEqual(abst.percentage, 90.0)

    def test_calculate_citation_metrics(self):
        """Verifies citation existence and fabrication rate calculations."""
        exist = EvaluationMetrics.calculate_citation_existence(total_queries=20, queries_with_citations=18)
        self.assertEqual(exist.percentage, 90.0)

        fab = EvaluationMetrics.calculate_fabricated_citation_rate(total_citations=50, nonexistent_citations=2)
        self.assertEqual(fab.percentage, 4.0)

    def test_calculate_latency_stats(self):
        """Verifies latency distribution statistics (mean, median, P95)."""
        latencies = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
        stats = EvaluationMetrics.calculate_latency_stats(latencies)
        self.assertEqual(stats["mean_ms"], 55.0)
        self.assertEqual(stats["median_ms"], 55.0)
        self.assertEqual(stats["p95_ms"], 100.0)
        self.assertEqual(stats["min_ms"], 10.0)
        self.assertEqual(stats["max_ms"], 100.0)

        # Empty list handling
        empty_stats = EvaluationMetrics.calculate_latency_stats([])
        self.assertEqual(empty_stats["mean_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
