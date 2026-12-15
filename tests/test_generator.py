"""
Unit Tests for Stage 5 Phase 5: LLM Answer Generation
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
from rag.llm_client import MockLLMClient, HeuristicExtractorClient
from rag.generator import FinancialAnswerGenerator


class TestGenerator(unittest.TestCase):
    """Test suite for Answer Generator and LLM Client interfaces."""

    def setUp(self):
        self.pq = ParsedQuery(
            raw_query="What was Apple's total net sales in 2023?",
            company="Apple",
            financial_year=2023
        )
        self.filters = RetrievalFilters(company_filter="Apple", year_filter=2023)
        self.raw_cands = [
            {
                "chunk_id": "apple_2023_c01",
                "company": "Apple",
                "document_year": 2023,
                "financial_year": 2023,
                "section_header": "Item 7. MD&A",
                "source_pages": [23],
                "text": "Total net sales were $383,285 million in 2023.",
                "rerank_score": 7.12
            }
        ]
        self.pack = EvidencePackBuilder.build(
            query=self.pq.raw_query,
            parsed_query=self.pq,
            filters=self.filters,
            raw_candidates=self.raw_cands
        )

    def test_01_mock_client_generation(self):
        mock_llm = MockLLMClient(
            default_response="Apple's total net sales in 2023 were $383,285 million [Evidence 1]."
        )
        generator = FinancialAnswerGenerator(llm_client=mock_llm)
        answer = generator.generate_answer(self.pack)
        self.assertEqual(answer, "Apple's total net sales in 2023 were $383,285 million [Evidence 1].")
        self.assertEqual(len(mock_llm.call_history), 1)
        self.assertIn("Total net sales were $383,285 million in 2023.", mock_llm.call_history[0]["user"])

    def test_02_abstention_on_empty_pack(self):
        empty_pack = EvidencePackBuilder.build(
            query="Unknown query",
            parsed_query=ParsedQuery(raw_query="Unknown query"),
            filters=RetrievalFilters(),
            raw_candidates=[]
        )
        generator = FinancialAnswerGenerator(llm_client=MockLLMClient())
        answer = generator.generate_answer(empty_pack)
        self.assertIn("couldn't find sufficient evidence", answer)

    def test_03_heuristic_extractor_generation(self):
        heuristic_client = HeuristicExtractorClient()
        generator = FinancialAnswerGenerator(llm_client=heuristic_client)
        answer = generator.generate_answer(self.pack)
        self.assertIn("$383,285 million", answer)
        self.assertIn("[Evidence 1]", answer)


if __name__ == "__main__":
    unittest.main()
