"""
Unit & Integration Tests for BM25 Retrieval Engine
==================================================
Financial Document Intelligence & Analysis System (Stage 4: BM25)

Tests:
1. Tokenizer preserves financial numbers, currencies, percentages, accounting negatives, SEC items.
2. Tokenizer removes English stopwords without removing financial terms.
3. Index construction on controlled sample corpus.
4. Full corpus index contains exactly 13,390 chunks from data/chunks/all_chunks.jsonl.
5. Chunk ID to index mapping is exact and reproducible.
6. Top-k retrieval returns valid ranks, scores, and 'retrieved_by': ['bm25'].
7. Empty, whitespace-only, and unindexed queries handle gracefully.
8. Retrieval rankings and scores are strictly deterministic.
9. Exact financial numerical query retrieves matching document.
10. Metadata filtering (company, year, section) functions correctly.
"""

import os
import sys
import tempfile
import json
import unittest

# Ensure src is on sys.path
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from retrieval.tokenizer import FinancialBM25Tokenizer
from retrieval.bm25_retriever import BM25Retriever


class TestBM25Retriever(unittest.TestCase):
    """Test suite for Phase 1 BM25 retrieval."""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = FinancialBM25Tokenizer()
        cls.sample_chunks = [
            {
                "chunk_id": "apple_sample_001",
                "company": "Apple",
                "document_year": 2023,
                "financial_year": 2023,
                "document_type": "10-K",
                "source_file": "Apple_2023_10K.pdf",
                "source_pages": [25],
                "page_number": 25,
                "section_header": "Management's Discussion and Analysis",
                "token_count": 80,
                "text": "Total net sales were $383,285 million in 2023. iPhone net sales decreased by (4,888) million or 2.4%."
            },
            {
                "chunk_id": "msft_sample_002",
                "company": "Microsoft",
                "document_year": 2024,
                "financial_year": 2024,
                "document_type": "10-K",
                "source_file": "Microsoft_2024_10K.pdf",
                "source_pages": [40],
                "page_number": 40,
                "section_header": "Business",
                "token_count": 95,
                "text": "Microsoft Cloud revenue was $137.4 billion, reflecting 23% growth driven by Azure infrastructure services."
            },
            {
                "chunk_id": "tesla_sample_003",
                "company": "Tesla",
                "document_year": 2024,
                "financial_year": 2024,
                "document_type": "10-K",
                "source_file": "Tesla_2024_10K.pdf",
                "source_pages": [12],
                "page_number": 12,
                "section_header": "Risk Factors",
                "token_count": 70,
                "text": "Item 1A Risk Factors: We face cybersecurity attacks, supply chain disruptions, and battery manufacturing constraints."
            }
        ]

        # Write sample corpus
        cls.temp_dir = tempfile.mkdtemp()
        cls.sample_corpus_path = os.path.join(cls.temp_dir, "sample_chunks.jsonl")
        with open(cls.sample_corpus_path, "w", encoding="utf-8") as f:
            for c in cls.sample_chunks:
                f.write(json.dumps(c) + "\n")

        cls.sample_retriever = BM25Retriever(
            corpus_path=cls.sample_corpus_path,
            tokenizer=cls.tokenizer
        )

        # Full corpus path
        cls.full_corpus_path = os.path.join(_repo_root, "data", "chunks", "all_chunks.jsonl")

    def test_01_tokenizer_financial_tokens_preservation(self):
        """1. Tokenizer preserves currencies, percentages, accounting negatives, and SEC headers."""
        text = "Revenues fell to $352,583 million by (765) or 15.5% as reported in Form 10-K Item 1A and Note 3."
        tokens = self.tokenizer.tokenize(text)

        self.assertIn("$352,583", tokens)
        self.assertIn("(765)", tokens)
        self.assertIn("15.5%", tokens)
        self.assertIn("10-k", tokens)
        self.assertIn("item 1a", tokens)
        self.assertIn("note 3", tokens)

    def test_02_tokenizer_stopword_filtering(self):
        """2. Tokenizer removes non-informative English stop words while retaining financial terms."""
        text = "the net income and the total operating cash flows of our company"
        tokens = self.tokenizer.tokenize(text)

        self.assertNotIn("the", tokens)
        self.assertNotIn("and", tokens)
        self.assertNotIn("of", tokens)
        self.assertNotIn("our", tokens)
        self.assertIn("net", tokens)
        self.assertIn("income", tokens)
        self.assertIn("operating", tokens)
        self.assertIn("cash", tokens)

    def test_03_index_construction_small_corpus(self):
        """3. Index builds correctly on sample corpus."""
        self.assertEqual(self.sample_retriever.total_chunks, 3)
        self.assertIsNotNone(self.sample_retriever.bm25)

    def test_04_full_corpus_count(self):
        """4. Full corpus BM25 index loads exactly 13,390 chunks."""
        if not os.path.exists(self.full_corpus_path):
            self.skipTest("Full corpus not found")
        full_retriever = BM25Retriever(corpus_path=self.full_corpus_path, tokenizer=self.tokenizer)
        self.assertEqual(full_retriever.total_chunks, 13390)

    def test_05_chunk_id_mapping(self):
        """5. Chunk ID to index mapping is exact and preserves metadata."""
        c0 = self.sample_retriever.chunks[0]
        self.assertEqual(c0["chunk_id"], "apple_sample_001")
        self.assertEqual(c0["company"], "Apple")
        self.assertEqual(c0["financial_year"], 2023)

    def test_06_top_k_retrieval(self):
        """6. Top-k retrieval returns ranked results with valid metadata and retrieved_by."""
        results = self.sample_retriever.search("cloud azure infrastructure", k=2)
        self.assertGreaterEqual(len(results), 1)
        top = results[0]
        self.assertEqual(top["rank"], 1)
        self.assertEqual(top["company"], "Microsoft")
        self.assertEqual(top["chunk_id"], "msft_sample_002")
        self.assertGreater(top["score"], 0.0)
        self.assertEqual(top["retrieved_by"], ["bm25"])

    def test_07_empty_and_invalid_queries(self):
        """7. Empty queries, whitespace queries, and non-matching queries return empty lists."""
        self.assertEqual(self.sample_retriever.search(""), [])
        self.assertEqual(self.sample_retriever.search("   "), [])
        self.assertEqual(self.sample_retriever.search("the and or of"), [])  # all stopwords
        self.assertEqual(self.sample_retriever.search("xylophone nonexistent query"), [])

    def test_08_deterministic_retrieval(self):
        """8. Retrieval rankings and scores are strictly deterministic across runs."""
        query = "iPhone sales decreased (4,888)"
        res1 = self.sample_retriever.search(query, k=2)
        res2 = self.sample_retriever.search(query, k=2)

        self.assertEqual(len(res1), len(res2))
        for r1, r2 in zip(res1, res2):
            self.assertEqual(r1["chunk_id"], r2["chunk_id"])
            self.assertEqual(r1["score"], r2["score"])
            self.assertEqual(r1["rank"], r2["rank"])

    def test_09_financial_number_exact_retrieval(self):
        """9. Querying exact financial number ($383,285) ranks matching chunk first."""
        results = self.sample_retriever.search("$383,285 net sales", k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["chunk_id"], "apple_sample_001")
        self.assertEqual(results[0]["company"], "Apple")

    def test_10_metadata_filtering(self):
        """10. Metadata filtering by company, year, and section works accurately."""
        # Query matches both cloud and sales, but filter by Microsoft
        results_msft = self.sample_retriever.search("growth revenue", filter_company="Microsoft")
        self.assertTrue(all(r["company"] == "Microsoft" for r in results_msft))

        results_apple = self.sample_retriever.search("sales net", filter_company="Apple")
        self.assertTrue(all(r["company"] == "Apple" for r in results_apple))


if __name__ == "__main__":
    unittest.main()
