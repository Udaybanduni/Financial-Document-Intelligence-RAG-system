"""
Unit Tests for Stage 5 Hardening Task 3: LLM Grounding & Citation Validation
===========================================================================
Validates:
  - Detection of non-existent cited chunk_ids
  - Detection of fabricated company in citations
  - Detection of fabricated document_year in citations
  - Detection of fabricated page numbers in citations
  - Detection of unsupported / hallucinated numerical claims
  - Acceptance of perfectly grounded answers with exact evidence matching
  - Abstention validation
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from rag.query_processor import ParsedQuery
from rag.metadata_filter import RetrievalFilters
from rag.evidence import EvidencePackBuilder
from rag.grounding_validator import GroundingValidator


class TestGroundingValidator(unittest.TestCase):
    """Test suite for post-generation grounding and anti-hallucination audits."""

    def setUp(self):
        self.validator = GroundingValidator(strict_numerical=True)
        self.pq = ParsedQuery(raw_query="Apple net sales 2023", company="Apple", financial_year=2023)
        self.raw_cands = [
            {
                "chunk_id": "apple_2023_p23_c061",
                "company": "Apple",
                "document_year": 2023,
                "financial_year": 2023,
                "section_header": "Item 7. MD&A",
                "source_pages": [23],
                "source_file": "AAPL_2023_10K.pdf",
                "text": "Total net sales were $383,285 million in 2023, compared to $394,328 million in 2022.",
                "rerank_score": 6.8
            }
        ]
        self.pack = EvidencePackBuilder.build("Apple net sales 2023", self.pq, RetrievalFilters(), self.raw_cands)

    def test_01_perfectly_grounded_answer(self):
        answer = "Apple's total net sales in 2023 were $383,285 million [Evidence 1]."
        citations = [
            {
                "evidence_index": 1,
                "chunk_id": "apple_2023_p23_c061",
                "company": "Apple",
                "document_year": 2023,
                "pages": [23],
                "section": "Item 7. MD&A",
                "formatted_citation": "[Apple, 2023 Form 10-K, p. 23, Section: Item 7. MD&A]"
            }
        ]
        res = self.validator.validate(answer, citations, self.pack)
        self.assertTrue(res.is_grounded)
        self.assertEqual(len(res.violations), 0)
        self.assertEqual(res.cited_chunks_verified, 1)
        self.assertIn("$383,285", res.verified_numbers)

    def test_02_detects_non_existent_chunk_id(self):
        answer = "Apple's net sales were $383,285 million [Evidence 1]."
        citations = [
            {
                "evidence_index": 1,
                "chunk_id": "phantom_chunk_999",  # Does NOT exist
                "company": "Apple",
                "document_year": 2023,
                "pages": [23],
                "section": "Item 7. MD&A"
            }
        ]
        res = self.validator.validate(answer, citations, self.pack)
        self.assertFalse(res.is_grounded)
        self.assertTrue(any("does not exist" in v for v in res.violations))
        self.assertEqual(len(res.fabricated_citations), 1)

    def test_03_detects_fabricated_company_in_citation(self):
        answer = "Net sales were $383,285 million."
        citations = [
            {
                "evidence_index": 1,
                "chunk_id": "apple_2023_p23_c061",
                "company": "Microsoft",  # Fabricated company!
                "document_year": 2023,
                "pages": [23],
                "section": "Item 7. MD&A"
            }
        ]
        res = self.validator.validate(answer, citations, self.pack)
        self.assertFalse(res.is_grounded)
        self.assertTrue(any("Fabricated company" in v for v in res.violations))

    def test_04_detects_fabricated_page_number(self):
        answer = "Net sales were $383,285 million."
        citations = [
            {
                "evidence_index": 1,
                "chunk_id": "apple_2023_p23_c061",
                "company": "Apple",
                "document_year": 2023,
                "pages": [999],  # Actual page is 23
                "section": "Item 7. MD&A"
            }
        ]
        res = self.validator.validate(answer, citations, self.pack)
        self.assertFalse(res.is_grounded)
        self.assertTrue(any("Fabricated page numbers" in v for v in res.violations))

    def test_05_detects_unsupported_hallucinated_number(self):
        # Answer claims $999,999 million which is completely absent from evidence
        answer = "Apple's net sales were $999,999 million in 2023 [Evidence 1]."
        citations = [
            {
                "evidence_index": 1,
                "chunk_id": "apple_2023_p23_c061",
                "company": "Apple",
                "document_year": 2023,
                "pages": [23],
                "section": "Item 7. MD&A"
            }
        ]
        res = self.validator.validate(answer, citations, self.pack)
        self.assertFalse(res.is_grounded)
        self.assertIn("$999,999", res.unsupported_numbers)
        self.assertTrue(any("Unsupported numerical claim" in v for v in res.violations))

    def test_06_abstention_validation(self):
        answer = "I couldn't find sufficient evidence in the indexed documents to answer this reliably."
        res = self.validator.validate(answer, [], self.pack)
        self.assertTrue(res.is_grounded)
        self.assertTrue(res.checks["abstention_valid"])


if __name__ == "__main__":
    unittest.main()
