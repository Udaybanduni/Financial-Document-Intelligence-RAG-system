"""
Unit & Integration Tests for Financial Reranker
===============================================
Financial Document Intelligence & Analysis System (Stage 4: Reranking)

Tests:
1. Model initialization and lazy loading.
2. Cross-Encoder scoring and re-ranking order.
3. Original retrieval metadata and provenance preservation.
4. Tracking of original rank vs new rank.
5. Top-N candidate scoping (only top-N evaluated, not entire corpus).
6. Edge case handling (empty candidate list, empty query).
7. Live CrossEncoder scoring on representative financial text.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock
import numpy as np

# Ensure src is on sys.path
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from retrieval.reranker import FinancialReranker


class TestFinancialReranker(unittest.TestCase):
    """Test suite for Phase 4 Cross-Encoder Reranker."""

    def setUp(self):
        self.mock_model = MagicMock()
        self.reranker = FinancialReranker(
            model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
            device="cpu",
            default_top_n=3
        )
        self.reranker._model = self.mock_model

        self.candidates = [
            {
                "chunk_id": "c1",
                "rank": 1,
                "score": 0.016,
                "rrf_score": 0.016,
                "dense_score": 0.85,
                "bm25_score": 10.2,
                "retrieved_by": ["dense", "bm25"],
                "company": "Apple",
                "financial_year": 2023,
                "text": "Apple reported record services revenue."
            },
            {
                "chunk_id": "c2",
                "rank": 2,
                "score": 0.014,
                "rrf_score": 0.014,
                "dense_score": 0.78,
                "bm25_score": 11.5,
                "retrieved_by": ["dense", "bm25"],
                "company": "Apple",
                "financial_year": 2023,
                "text": "iPhone net sales reached $200 billion."
            },
            {
                "chunk_id": "c3",
                "rank": 3,
                "score": 0.012,
                "rrf_score": 0.012,
                "dense_score": 0.65,
                "bm25_score": None,
                "retrieved_by": ["dense"],
                "company": "Apple",
                "financial_year": 2023,
                "text": "General legal proceedings and governance."
            }
        ]

    def test_01_reranker_initialization(self):
        """1. Reranker initializes with default or custom configuration."""
        r = FinancialReranker(default_top_n=10)
        self.assertEqual(r.default_top_n, 10)
        self.assertEqual(r.model_name, "cross-encoder/ms-marco-MiniLM-L-6-v2")

    def test_02_rerank_scoring_and_ordering(self):
        """2. Candidates re-ordered strictly according to Cross-Encoder predictions."""
        # Suppose cross-encoder scores c2 highest (3.5), c1 second (1.2), c3 lowest (-2.0)
        self.mock_model.predict.return_value = np.array([1.2, 3.5, -2.0])

        results = self.reranker.rerank("iPhone revenue", self.candidates)

        self.assertEqual(len(results), 3)
        self.assertEqual(results[0]["chunk_id"], "c2")
        self.assertEqual(results[0]["rank"], 1)
        self.assertEqual(results[0]["rerank_score"], 3.5)

        self.assertEqual(results[1]["chunk_id"], "c1")
        self.assertEqual(results[1]["rank"], 2)
        self.assertEqual(results[1]["rerank_score"], 1.2)

        self.assertEqual(results[2]["chunk_id"], "c3")
        self.assertEqual(results[2]["rank"], 3)
        self.assertEqual(results[2]["rerank_score"], -2.0)

    def test_03_metadata_and_provenance_preservation(self):
        """3. All original metadata, chunk text, and retrieval scores are preserved."""
        self.mock_model.predict.return_value = np.array([0.5, 0.8, -1.0])
        results = self.reranker.rerank("query", self.candidates)

        for r in results:
            self.assertIn("company", r)
            self.assertIn("financial_year", r)
            self.assertIn("retrieved_by", r)
            self.assertIn("dense_score", r)
            self.assertIn("rrf_score", r)
            self.assertIn("text", r)

    def test_04_original_rank_tracking(self):
        """4. Original pre-rerank rank is captured in 'original_rank'."""
        self.mock_model.predict.return_value = np.array([1.0, 2.0, 0.5])
        results = self.reranker.rerank("query", self.candidates)

        c2 = next(r for r in results if r["chunk_id"] == "c2")
        self.assertEqual(c2["original_rank"], 2)
        self.assertEqual(c2["rank"], 1)

        c1 = next(r for r in results if r["chunk_id"] == "c1")
        self.assertEqual(c1["original_rank"], 1)
        self.assertEqual(c1["rank"], 2)

    def test_05_top_n_candidate_selection(self):
        """5. Only top-N candidates are passed to the model when top_n is specified."""
        four_candidates = self.candidates + [{
            "chunk_id": "c4", "rank": 4, "text": "Fourth text"
        }]
        self.mock_model.predict.return_value = np.array([2.0, 1.0])

        results = self.reranker.rerank("query", four_candidates, top_n=2)

        # Predict should have received exactly 2 pairs
        self.assertEqual(self.mock_model.predict.call_count, 1)
        pairs_passed = self.mock_model.predict.call_args[0][0]
        self.assertEqual(len(pairs_passed), 2)
        self.assertEqual(len(results), 2)

    def test_06_empty_query_or_candidates(self):
        """6. Empty queries or candidate lists return gracefully without invoking model."""
        self.assertEqual(self.reranker.rerank("", self.candidates), self.candidates)
        self.assertEqual(self.reranker.rerank("query", []), [])
        self.mock_model.predict.assert_not_called()

    def test_07_live_cross_encoder_rerank(self):
        """7. Live CrossEncoder scoring on representative financial text."""
        live_reranker = FinancialReranker(device="cpu", default_top_n=2)
        sample = [
            {"chunk_id": "a", "text": "Apple designs smartphones and iPhone products."},
            {"chunk_id": "b", "text": "Cows graze in the pasture on sunny afternoons."}
        ]
        res = live_reranker.rerank("iPhone smartphones", sample)
        self.assertEqual(len(res), 2)
        self.assertEqual(res[0]["chunk_id"], "a")
        self.assertGreater(res[0]["rerank_score"], res[1]["rerank_score"])


if __name__ == "__main__":
    unittest.main()
