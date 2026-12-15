import os
import sys
import unittest
from unittest.mock import MagicMock

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from rag.retriever import FinancialRAGRetriever, RAGRetrieverConfig
from rag.query_processor import FinancialQueryProcessor, ParsedQuery


class TestRAGRetriever(unittest.TestCase):
    """Test suite for FinancialRAGRetriever orchestration and provenance preservation."""

    def setUp(self):
        self.mock_hybrid = MagicMock()
        self.mock_reranker = MagicMock()
        self.processor = FinancialQueryProcessor()
        self.config = RAGRetrieverConfig(
            rrf_top_k=20,
            rerank_top_n=10,
            final_evidence_count=3,
            rrf_alpha=0.5
        )
        self.retriever = FinancialRAGRetriever(
            hybrid_retriever=self.mock_hybrid,
            reranker=self.mock_reranker,
            query_processor=self.processor,
            config=self.config
        )

    def test_01_configuration_honored(self):
        self.assertEqual(self.retriever.config.rrf_top_k, 20)
        self.assertEqual(self.retriever.config.rerank_top_n, 10)
        self.assertEqual(self.retriever.config.final_evidence_count, 3)

    def test_02_retrieval_flow_and_provenance(self):
        query = "What was Apple's total net sales in 2023?"

        # Mock hybrid results
        mock_candidates = [
            {
                "chunk_id": f"apple_2023_c0{i}",
                "company": "Apple",
                "document_year": 2023,
                "financial_year": 2023,
                "source_file": "AAPL_2023_10K.pdf",
                "source_pages": [23, 24],
                "section_header": "Item 7. MD&A",
                "dense_score": 0.88 - i * 0.05,
                "bm25_score": 15.2 - i * 1.0,
                "rrf_score": 0.016 - i * 0.001,
                "text": f"Apple net sales disclosure paragraph {i}."
            }
            for i in range(1, 6)
        ]
        self.mock_hybrid.retrieve.return_value = mock_candidates

        # Mock reranker returning in reversed order
        reranked = [dict(c) for c in reversed(mock_candidates)]
        for idx, item in enumerate(reranked, start=1):
            item["rerank_score"] = 5.0 - idx * 0.5
            item["original_rank"] = len(mock_candidates) - idx + 1
        self.mock_reranker.rerank.return_value = reranked

        evidence, filters, parsed = self.retriever.retrieve(query)

        # Verify parsed query
        self.assertEqual(parsed.company, "Apple")
        self.assertEqual(parsed.financial_year, 2023)

        # Verify filters applied
        self.assertEqual(filters.company_filter, "Apple")
        self.assertEqual(filters.year_filter, 2023)

        # Verify top final_evidence_count is 3
        self.assertEqual(len(evidence), 3)

        # Verify provenance fields
        top1 = evidence[0]
        self.assertEqual(top1["evidence_rank"], 1)
        self.assertIn("chunk_id", top1)
        self.assertIn("company", top1)
        self.assertIn("document_year", top1)
        self.assertIn("financial_year", top1)
        self.assertIn("source_file", top1)
        self.assertIn("source_pages", top1)
        self.assertIn("section_header", top1)
        self.assertIn("dense_score", top1)
        self.assertIn("bm25_score", top1)
        self.assertIn("rrf_score", top1)
        self.assertIn("rerank_score", top1)
        self.assertIn("text", top1)

    def test_03_empty_query(self):
        evidence, filters, parsed = self.retriever.retrieve("")
        self.assertEqual(evidence, [])
        self.assertEqual(parsed.raw_query, "")


if __name__ == "__main__":
    unittest.main()
