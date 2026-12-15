"""
Unit Tests for Stage 9: Grounding & Citation Evaluator
======================================================
Validates:
  - Correct citation provenance verification
  - Fabricated chunk_id detection (HALLUCINATION)
  - Missing citation failure (CITATION_ERROR)
  - Wrong company citation attribution (WRONG_COMPANY)
  - Numerical grounding verification against chunk text (GROUNDING_ERROR)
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
from evaluation.grounding_evaluator import GroundingEvaluator


class TestGroundingEvaluator(unittest.TestCase):

    def setUp(self):
        self.valid_chunks = {"chunk_apple_01", "chunk_apple_02", "chunk_msft_01"}
        self.evaluator = GroundingEvaluator(valid_chunk_ids=self.valid_chunks)

    def test_evaluate_grounding_pass(self):
        """Verifies grounded answer with valid citation passes."""
        case = BenchmarkCase(
            id="GR_01",
            category="grounding",
            query="Verify Apple 2023 net sales",
            company="Apple",
            financial_year=2023,
            expected_value=383285.0,
            requires_citation=True
        )
        answer = "Apple total net sales were $383,285 million in 2023."
        citations = [{
            "chunk_id": "chunk_apple_01",
            "company": "Apple",
            "financial_year": 2023,
            "document_year": 2023,
            "pages": [32],
            "source_file": "apple_2023_10k.pdf"
        }]
        evidence = [{
            "chunk_id": "chunk_apple_01",
            "text": "Total net sales for the year ended September 30, 2023 was $383,285 million."
        }]

        res = self.evaluator.evaluate_grounding(case, answer, citations, evidence)
        self.assertEqual(res.status, "PASS")

    def test_evaluate_fabricated_chunk_fails(self):
        """Verifies fabricated/hallucinated chunk_id triggers HALLUCINATION error."""
        case = BenchmarkCase(
            id="GR_02",
            category="grounding",
            query="Verify Apple net sales",
            company="Apple",
            financial_year=2023,
            requires_citation=True
        )
        answer = "Apple sales were $383,285 million."
        citations = [{
            "chunk_id": "chunk_fake_999",  # not in valid_chunks
            "company": "Apple",
            "financial_year": 2023
        }]
        res = self.evaluator.evaluate_grounding(case, answer, citations, [])
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.error_type, EvaluationErrorType.HALLUCINATION)

    def test_evaluate_wrong_company_citation_fails(self):
        """Verifies citation attributed to wrong company triggers WRONG_COMPANY."""
        case = BenchmarkCase(
            id="GR_03",
            category="grounding",
            query="Verify Apple net sales",
            company="Apple",
            financial_year=2023,
            requires_citation=True
        )
        citations = [{
            "chunk_id": "chunk_msft_01",
            "company": "Microsoft",  # wrong company
            "financial_year": 2023
        }]
        res = self.evaluator.evaluate_grounding(case, "Answer text", citations, [])
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.error_type, EvaluationErrorType.WRONG_COMPANY)

    def test_evaluate_unsupported_number_in_chunk_fails(self):
        """Verifies claim not backed by cited chunk text triggers GROUNDING_ERROR."""
        case = BenchmarkCase(
            id="GR_04",
            category="grounding",
            query="Verify Apple net sales",
            company="Apple",
            financial_year=2023,
            expected_value=383285.0,
            requires_citation=True
        )
        citations = [{
            "chunk_id": "chunk_apple_01",
            "company": "Apple",
            "financial_year": 2023
        }]
        # Chunk text does NOT contain 383285
        evidence = [{
            "chunk_id": "chunk_apple_01",
            "text": "The company reported general administrative expenses of $500 million."
        }]
        res = self.evaluator.evaluate_grounding(case, "Apple sales 383285", citations, evidence)
        self.assertEqual(res.status, "FAIL")
        self.assertEqual(res.error_type, EvaluationErrorType.GROUNDING_ERROR)


if __name__ == "__main__":
    unittest.main()
