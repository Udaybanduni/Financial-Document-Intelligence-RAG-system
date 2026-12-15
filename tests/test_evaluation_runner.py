"""
Unit Tests for Stage 9: Evaluation Runner & Report Generator
=============================================================
Validates:
  - EvaluationRunner multi-category dispatch
  - Aggregation of EvaluationRunSummary
  - ReportGenerator rendering of Markdown and JSON reports
  - Compliance with report sections (Benchmark Summary, Retrieval, QA, Grounding, Analytics, Intelligence, Risk, Latency, Error Distribution, Reproducibility)
"""

import os
import sys
import tempfile
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from evaluation.evaluation_types import BenchmarkCase, EvaluationResult
from evaluation.evaluation_runner import EvaluationRunner, EvaluationRunSummary
from evaluation.report_generator import ReportGenerator


class TestEvaluationRunnerAndReports(unittest.TestCase):

    def test_runner_and_report_generation(self):
        """Verifies full benchmark run and report generation."""
        cases = [
            BenchmarkCase(id="R1", category="retrieval", query="Apple revenue", expected_chunk_ids=["c1"], company="Apple"),
            BenchmarkCase(id="QA1", category="rag_qa", query="What was Apple revenue?", expected_value=383285.0, company="Apple", requires_citation=True),
            BenchmarkCase(id="GR1", category="grounding", query="Verify citation", company="Apple", expected_value=383285.0),
            BenchmarkCase(id="A1", category="analytics", query="Calculate YoY", expected_value=-2.80, expected_unit="%"),
            BenchmarkCase(id="INT1", category="intelligence", query="Analyze trend", company="Microsoft", expected_value="sustained_growth"),
            BenchmarkCase(id="RSK1", category="risk", query="Detect contraction", company="Apple", expected_signals=["revenue_contraction"])
        ]

        precomputed = {
            "R1": [{"chunk_id": "c1", "company": "Apple", "financial_year": 2023}],
            "QA1": {
                "answer": "Apple revenue was $383,285 million in 2023.",
                "abstained": False,
                "citations": [{"chunk_id": "c1", "company": "Apple", "financial_year": 2023}],
                "evidence": [{"chunk_id": "c1", "company": "Apple", "financial_year": 2023}],
                "filters_applied": {"company": "Apple"}
            },
            "GR1": {
                "answer": "Apple revenue was $383,285 million.",
                "citations": [{"chunk_id": "c1", "company": "Apple", "financial_year": 2023}],
                "evidence": [{"chunk_id": "c1", "text": "Net sales: 383,285 million."}]
            },
            "A1": {"result_value": -2.80, "result_unit": "%"},
            "INT1": {"company": "Microsoft", "trajectory": "sustained_growth"},
            "RSK1": {
                "company_profiles": {
                    "Apple": {
                        "active_signals": [{"signal_type": "revenue_contraction"}],
                        "composite_patterns": []
                    }
                }
            }
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            runner = EvaluationRunner()
            summary = runner.run_benchmark(cases, precomputed_data=precomputed)

            self.assertEqual(summary.total_cases, 6)
            self.assertEqual(summary.total_passed, 6)
            self.assertEqual(summary.overall_accuracy_pct, 100.0)

            # Test report generation
            meta = {
                "benchmark_version": "1.0.0",
                "chunks_count": 13390,
                "vectors_count": 13390,
                "pdfs_count": 36,
                "companies_count": 11
            }
            files = ReportGenerator.save_report(summary, output_dir=tmp_dir, reproducibility_meta=meta)
            self.assertTrue(os.path.exists(files["markdown"]))
            self.assertTrue(os.path.exists(files["json"]))

            with open(files["markdown"], "r", encoding="utf-8") as f:
                content = f.read()
                self.assertIn("STAGE 9: EVALUATION & OBSERVABILITY REPORT", content)
                self.assertIn("Benchmark Behavioral Pass Rate", content)
                self.assertNotIn("System Accuracy = 100%", content)
                self.assertIn("Centralized Numerical Evaluation Tolerances", content)
                self.assertIn("Actual System Performance Metrics", content)
                self.assertIn("1. Benchmark Summary", content)
                self.assertIn("2. Retrieval Results", content)
                self.assertIn("12. Reproducibility Metadata", content)
                self.assertIn("13. Known Limitations", content)

    def test_requirement_i_behavioral_pass_rate_vs_performance_distinction(self):
        """
        Requirement I: Explicitly verifies that Benchmark Behavioral Pass Rate is distinguished
        from raw subsystem performance metrics and includes the mandatory disclaimer.
        """
        cases = [
            BenchmarkCase(id="POS_1", category="retrieval", query="Apple revenue", expected_chunk_ids=["c1"], company="Apple", expected_status="success"),
            BenchmarkCase(id="NEG_1", category="retrieval", query="Netflix stream", company="Netflix", expected_status="abstain")
        ]
        precomputed = {
            "POS_1": [{"chunk_id": "c1", "company": "Apple", "financial_year": 2023}],
            "NEG_1": []  # correctly abstains / rejects
        }

        runner = EvaluationRunner()
        summary = runner.run_benchmark(cases, precomputed_data=precomputed)

        # 1. Behavioral pass rate is 100% because both expected behaviors were satisfied
        self.assertEqual(summary.benchmark_behavioral_pass_rate_pct, 100.0)

        # 2. Markdown output verifies separation and required disclaimer
        report_md = ReportGenerator.generate_markdown_report(summary)
        self.assertIn("Benchmark Behavioral Pass Rate", report_md)
        self.assertNotIn("System Accuracy = 100%", report_md)
        self.assertIn("This represents correct matching of expected benchmark behavior", report_md)
        self.assertIn("Actual System Performance Metrics", report_md)

        # 3. Retrieval metrics show separate positive vs negative denominators
        ret_metrics = summary.category_summaries["retrieval"].metrics
        self.assertEqual(ret_metrics["Hit@1"].denominator, 1)  # only positive case
        self.assertEqual(ret_metrics["Negative_Rejection_Accuracy"].denominator, 1)  # only negative case


if __name__ == "__main__":
    unittest.main()
