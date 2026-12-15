"""
Unit & Integration Tests for Hybrid Retrieval & RRF
===================================================
Financial Document Intelligence & Analysis System (Stage 4: Hybrid + RRF)

Tests:
1. Initialization and configuration.
2. Exact RRF mathematical formula verification.
3. Proper 'retrieved_by' attribution (['dense'], ['bm25'], ['dense', 'bm25']).
4. Original dense score, BM25 score, dense rank, BM25 rank preservation.
5. Full chunk metadata and source traceability preservation.
6. Alpha weighting effects (0.0, 0.5, 1.0) and validation.
7. Deterministic fusion results across repeat runs.
8. Empty query handling.
9. End-to-end integration against active FAISS index and BM25 index.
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

from retrieval.hybrid_retriever import HybridRetriever


class TestHybridRetrieval(unittest.TestCase):
    """Test suite for Phase 2 (Hybrid) and Phase 3 (RRF)."""

    def setUp(self):
        # Create mock retrievers for deterministic unit testing
        self.mock_dense = MagicMock()
        self.mock_bm25 = MagicMock()

        self.dense_sample = [
            {"chunk_id": "c1", "score": 0.88, "rank": 1, "company": "Apple", "financial_year": 2023, "text": "Apple text c1"},
            {"chunk_id": "c2", "score": 0.75, "rank": 2, "company": "Microsoft", "financial_year": 2024, "text": "Microsoft text c2"},
            {"chunk_id": "c3", "score": 0.65, "rank": 3, "company": "Amazon", "financial_year": 2023, "text": "Amazon text c3"}
        ]
        self.bm25_sample = [
            {"chunk_id": "c2", "score": 12.5, "rank": 1, "company": "Microsoft", "financial_year": 2024, "text": "Microsoft text c2"},
            {"chunk_id": "c4", "score": 10.2, "rank": 2, "company": "Tesla", "financial_year": 2024, "text": "Tesla text c4"},
            {"chunk_id": "c1", "score": 8.1, "rank": 3, "company": "Apple", "financial_year": 2023, "text": "Apple text c1"}
        ]

        self.mock_dense.search.return_value = self.dense_sample
        self.mock_bm25.search.return_value = self.bm25_sample

        self.retriever = HybridRetriever(
            dense_engine=self.mock_dense,
            bm25_retriever=self.mock_bm25,
            default_alpha=0.5,
            rrf_k=60
        )

    def test_01_rrf_scoring_formula(self):
        """1. RRF formula produces mathematically exact reciprocal rank scores."""
        # For c2: dense_rank=2, bm25_rank=1
        # dense_contrib = 0.5 / (60 + 2) = 0.5 / 62 = 0.008064516
        # bm25_contrib = 0.5 / (60 + 1) = 0.5 / 61 = 0.008196721
        # total = 0.016261237
        results = self.retriever.retrieve("test query", k=4)
        c2 = next(r for r in results if r["chunk_id"] == "c2")
        expected_c2_rrf = round(0.5 / 62 + 0.5 / 61, 8)
        self.assertAlmostEqual(c2["rrf_score"], expected_c2_rrf, places=6)

    def test_02_retrieved_by_tagging(self):
        """2. 'retrieved_by' tag correctly identifies dense-only, bm25-only, and both."""
        results = self.retriever.retrieve("test query", k=4)
        tag_map = {r["chunk_id"]: r["retrieved_by"] for r in results}

        # c1 and c2 appear in both
        self.assertEqual(tag_map["c1"], ["dense", "bm25"])
        self.assertEqual(tag_map["c2"], ["dense", "bm25"])
        # c3 is only in dense
        self.assertEqual(tag_map["c3"], ["dense"])
        # c4 is only in bm25
        self.assertEqual(tag_map["c4"], ["bm25"])

    def test_03_score_and_rank_preservation(self):
        """3. Dense score, dense rank, BM25 score, and BM25 rank are preserved in output."""
        results = self.retriever.retrieve("test query", k=4)
        c2 = next(r for r in results if r["chunk_id"] == "c2")
        self.assertEqual(c2["dense_rank"], 2)
        self.assertEqual(c2["dense_score"], 0.75)
        self.assertEqual(c2["bm25_rank"], 1)
        self.assertEqual(c2["bm25_score"], 12.5)

        c3 = next(r for r in results if r["chunk_id"] == "c3")
        self.assertEqual(c3["dense_rank"], 3)
        self.assertEqual(c3["dense_score"], 0.65)
        self.assertIsNone(c3["bm25_rank"])
        self.assertIsNone(c3["bm25_score"])

    def test_04_metadata_preservation(self):
        """4. Chunk metadata (company, year, text) is completely preserved."""
        results = self.retriever.retrieve("test query", k=4)
        for r in results:
            self.assertIn("company", r)
            self.assertIn("financial_year", r)
            self.assertIn("text", r)
            self.assertIsNotNone(r["company"])

    def test_05_alpha_weighting_effects(self):
        """5. Alpha weighting shifts ranking towards dense or BM25 correctly."""
        # When alpha=1.0 (pure dense), c1 (dense rank 1) must beat c2 (dense rank 2)
        dense_first = self.retriever.retrieve("test query", k=2, alpha=1.0)
        self.assertEqual(dense_first[0]["chunk_id"], "c1")

        # When alpha=0.0 (pure BM25), c2 (bm25 rank 1) must beat c1 (bm25 rank 3)
        bm25_first = self.retriever.retrieve("test query", k=2, alpha=0.0)
        self.assertEqual(bm25_first[0]["chunk_id"], "c2")

    def test_06_alpha_validation(self):
        """6. Invalid alpha values outside [0.0, 1.0] raise ValueError."""
        with self.assertRaises(ValueError):
            self.retriever.retrieve("query", alpha=-0.1)
        with self.assertRaises(ValueError):
            self.retriever.retrieve("query", alpha=1.5)

    def test_07_deterministic_ranking(self):
        """7. Identical queries yield strictly deterministic rankings and scores."""
        r1 = self.retriever.retrieve("deterministic test", k=3)
        r2 = self.retriever.retrieve("deterministic test", k=3)

        self.assertEqual(len(r1), len(r2))
        for item1, item2 in zip(r1, r2):
            self.assertEqual(item1["chunk_id"], item2["chunk_id"])
            self.assertEqual(item1["rrf_score"], item2["rrf_score"])
            self.assertEqual(item1["rank"], item2["rank"])

    def test_08_empty_query(self):
        """8. Empty query string returns empty results list."""
        self.assertEqual(self.retriever.retrieve(""), [])
        self.assertEqual(self.retriever.retrieve("   "), [])

    def test_09_end_to_end_corpus_hybrid_retrieval(self):
        """9. Integration test loading live FAISS store + live BM25 on all_chunks.jsonl."""
        vector_store_dir = os.path.join(_repo_root, "data", "vector_store")
        corpus_path = os.path.join(_repo_root, "data", "chunks", "all_chunks.jsonl")

        if not (os.path.exists(vector_store_dir) and os.path.exists(corpus_path)):
            self.skipTest("Active vector store or corpus missing")

        hybrid = HybridRetriever.load(vector_store_dir=vector_store_dir, corpus_path=corpus_path)
        results = hybrid.retrieve("Apple iPhone revenue and services growth", k=5)

        self.assertEqual(len(results), 5)
        for r in results:
            self.assertIn("chunk_id", r)
            self.assertIn("score", r)
            self.assertIn("rrf_score", r)
            self.assertIn("retrieved_by", r)
            self.assertIn("company", r)
            self.assertGreater(r["rrf_score"], 0.0)


if __name__ == "__main__":
    unittest.main()
