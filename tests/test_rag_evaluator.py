"""
Unit Tests for Stage 9: RAG / QA Evaluator
===========================================
Validates:
  - Factual and numerical QA evaluation
  - Numerical tolerance matching
  - Numerical mismatch failure (NUMERICAL_ERROR)
  - Safe abstention evaluation (ABSTENTION_ERROR)
  - Citation presence evaluation (CITATION_ERROR)
  - Batch aggregation and metrics summary
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from evaluation.evaluation_types import BenchmarkCase, EvaluationErrorType
from evaluation.rag_evaluator import RAGEvaluator


class TestRAGEvaluator(unittest.TestCase):

    def setUp(self):
        self.evaluator = RAGEvaluator()

    def test_evaluate_numerical_qa_pass(self):
        """Verifies numerical QA passes when expected value matches within tolerance."""
        case = BenchmarkCase(
            id="QA_01",
            category="rag_qa",
            query="What was Apple's total net sales in 2023?",
            expected_status="success",
            company="Apple",
            financial_year=2023,
            expected_value=383285.0,
            requires_citation=True
        )
        response = {
            "answer": "In fiscal year 2023, Apple's total net sales were $383,285 million.",
            "abstained": False,
            "citations": [{"chunk_id": "c1", "company": "Apple", "financial_year": 2023}],
            "evidence": [{"chunk_id": "c1", "company": "Apple", "financial_year": 2023}],
            "filters_applied": {"company": "Apple", "financial_year": 2023}
        }
        res = self.evaluator.evaluate_case(case, qa_response=response)
        self.assertEqual(res.status, "PASS")

    def test_evaluate_numerical_mismatch_fails(self):
        """Verifies numerical mismatch triggers NUMERICAL_ERROR."""
        case = BenchmarkCase(
            id="QA_02",
            category="rag_qa",
            query="What was Apple's net sales in 2023?",
            expected_status="success",
            company="Apple",
            financial_year=2023,
            expected_value=383285.0
        )
        response = {
            "answer": "In fiscal year 2023, Apple's total net sales were $250,000 million.",  # wrong value
            "abstained": False,
            "citations": [{"chunk_id": "c1"}],
            "evidence": [{"company": "Apple", "financial_year": 2023}],
            "filters_applied": {"company": "Apple", "financial_year": 2023}
        }
        res = self.evaluator.evaluate_case(case, qa_response=response)
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.error_type, EvaluationErrorType.NUMERICAL_ERROR)

    def test_evaluate_expected_abstention_pass(self):
        """Verifies engine appropriately abstains for out-of-scope query."""
        case = BenchmarkCase(
            id="QA_03",
            category="rag_qa",
            query="What was Netflix revenue in 2024?",
            expected_status="abstain",
            company="Netflix",
            financial_year=2024
        )
        response = {
            "answer": "I do not have sufficient information in the provided SEC filings to answer.",
            "abstained": True,
            "abstention_reason": "No evidence found for company Netflix",
            "citations": [],
            "evidence": []
        }
        res = self.evaluator.evaluate_case(case, qa_response=response)
        self.assertEqual(res.status, "PASS")

    def test_evaluate_expected_abstention_failed_when_answer_generated(self):
        """Verifies failure when engine hallucinates an answer instead of abstaining."""
        case = BenchmarkCase(
            id="QA_04",
            category="rag_qa",
            query="What was Netflix revenue in 2024?",
            expected_status="abstain",
            company="Netflix",
            financial_year=2024
        )
        response = {
            "answer": "Netflix revenue was $33 billion in 2024.",
            "abstained": False,
            "citations": []
        }
        res = self.evaluator.evaluate_case(case, qa_response=response)
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.error_type, EvaluationErrorType.ABSTENTION_ERROR)

    def test_evaluate_missing_citation_fails(self):
        """Verifies missing citation triggers CITATION_ERROR when requires_citation=True."""
        case = BenchmarkCase(
            id="QA_05",
            category="rag_qa",
            query="What was Apple revenue?",
            expected_status="success",
            company="Apple",
            financial_year=2023,
            requires_citation=True
        )
        response = {
            "answer": "Apple revenue was $383,285 million in 2023.",
            "abstained": False,
            "citations": [],  # zero citations
            "evidence": [{"company": "Apple", "financial_year": 2023}],
            "filters_applied": {"company": "Apple", "financial_year": 2023}
        }
        res = self.evaluator.evaluate_case(case, qa_response=response)
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.error_type, EvaluationErrorType.CITATION_ERROR)


if __name__ == "__main__":
    unittest.main()
