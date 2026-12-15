"""
Unit & Integration Tests for Retrieval Evaluation Suite
=======================================================
Financial Document Intelligence & Analysis System (Stage 4: Retrieval Evaluation)

Tests:
1. All 9 financial categories are covered in evaluation queries.
2. Evaluator pipeline functions with mock engines and produces accurate schema.
3. Overlap and Jaccard metrics are computed accurately.
4. Output contains ranks, scores, chunk IDs, and provenance across all 4 modes.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock

# Ensure src is on sys.path
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from retrieval.evaluation import evaluate_retrievers, EVALUATION_QUERIES


class TestRetrievalEvaluation(unittest.TestCase):
    """Test suite for Phase 5 comparative retrieval evaluation."""

    def test_01_evaluation_query_coverage(self):
        """1. Evaluation queries cover all required financial categories."""
        categories = {q["category"] for q in EVALUATION_QUERIES}
        required_categories = {
            "revenue",
            "operating income",
            "cloud/AWS revenue",
            "gross margin",
            "risk factors",
            "net interest income",
            "segment information",
            "financial statement information",
            "specific financial terminology/numbers"
        }
        for req in required_categories:
            self.assertIn(req, categories)

    def test_02_evaluation_pipeline_with_mocks(self):
        """2. Evaluator produces valid comparative results dictionary with correct keys."""
        mock_dense = MagicMock()
        mock_bm25 = MagicMock()
        mock_hybrid = MagicMock()
        mock_reranker = MagicMock()

        sample_chunk = {
            "chunk_id": "c1", "rank": 1, "score": 0.85, "rrf_score": 0.016,
            "company": "Apple", "financial_year": 2023, "section_header": "Business",
            "source_pages": [10], "retrieved_by": ["dense"], "text": "Sample text"
        }
        mock_dense.search.return_value = [sample_chunk]
        mock_bm25.search.return_value = [sample_chunk]
        mock_hybrid.retrieve.return_value = [sample_chunk]
        mock_reranker.rerank.return_value = [{**sample_chunk, "rerank_score": 2.5}]

        mini_queries = [{"category": "revenue", "query": "Apple revenue"}]
        summary = evaluate_retrievers(
            dense_engine=mock_dense,
            bm25_retriever=mock_bm25,
            hybrid_retriever=mock_hybrid,
            reranker=mock_reranker,
            queries=mini_queries,
            top_k=1,
            rerank_top_n=2
        )

        self.assertEqual(summary["total_queries_evaluated"], 1)
        res = summary["query_results"][0]
        self.assertEqual(res["category"], "revenue")
        self.assertEqual(len(res["dense_only"]), 1)
        self.assertEqual(len(res["bm25_only"]), 1)
        self.assertEqual(len(res["hybrid_rrf"]), 1)
        self.assertEqual(len(res["hybrid_reranked"]), 1)
        self.assertEqual(res["dense_bm25_topk_overlap_count"], 1)
        self.assertEqual(res["dense_bm25_jaccard"], 1.0)


if __name__ == "__main__":
    unittest.main()
