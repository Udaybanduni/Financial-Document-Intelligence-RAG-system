"""
Unit & Integration Tests for Embeddings & FAISS Vector Indexing
==============================================================
Financial Document Intelligence & Analysis System (Stage 3: Embeddings + Vector Indexing)

Tests:
1. Embedding model loads successfully.
2. Embedding dimension is consistent (768 for BAAI/bge-base-en-v1.5).
3. Number of generated embeddings equals number of input chunks.
4. No missing/empty embeddings generated.
5. Embedding vectors have expected dimensions and float32 dtype.
6. L2 normalization works correctly (norm == 1.0).
7. FAISS index size equals number of added embeddings.
8. Vector-to-chunk mapping is preserved exactly.
9. Search returns exactly k results when enough documents exist.
10. Search results contain valid metadata.
11. Search is deterministic for the same query/model/index.
12. Saved FAISS index can be reloaded without corruption.
13. Saved metadata can be reloaded completely.
14. Query search works accurately after reload.
"""

import os
import sys
import json
import shutil
import tempfile
import unittest
import numpy as np
import faiss

# Ensure src is on sys.path
_src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from embeddings.config import EmbeddingConfig
from embeddings.embedder import FinancialEmbedder
from embeddings.vector_store import FAISSVectorStore
from embeddings.search import SemanticSearchEngine


class TestEmbeddingsAndVectorStore(unittest.TestCase):
    """Test suite verifying Stage 3 embedding model, FAISS index, and semantic retrieval."""

    @classmethod
    def setUpClass(cls):
        cls.config = EmbeddingConfig(
            model_name="BAAI/bge-base-en-v1.5",
            embedding_dimension=768,
            batch_size=8,
            device="cpu"
        )
        cls.embedder = FinancialEmbedder(cls.config)

        # Sample financial chunks for testing
        cls.test_chunks = [
            {
                "chunk_id": "apple_2025_p1_c001",
                "company": "Apple",
                "document_year": 2025,
                "financial_year": 2025,
                "document_type": "10-K",
                "source_file": "Apple_2025_10k.pdf",
                "source_pages": [1, 2],
                "page_number": 1,
                "section_header": "Business",
                "token_count": 680,
                "text": "Apple designs, manufactures and markets smartphones, personal computers, tablets and wearables. iPhone net sales increased by 5.2% to $201,183 million in fiscal 2025."
            },
            {
                "chunk_id": "microsoft_2025_p12_c002",
                "company": "Microsoft",
                "document_year": 2025,
                "financial_year": 2025,
                "document_type": "10-K",
                "source_file": "Microsoft_2025_10k.pdf",
                "source_pages": [12],
                "page_number": 12,
                "section_header": "Risk Factors",
                "token_count": 710,
                "text": "Our cloud computing platforms face intense competition, security threats, cybersecurity breaches, and service interruptions that could adversely affect operating results."
            },
            {
                "chunk_id": "tesla_2024_p35_c003",
                "company": "Tesla",
                "document_year": 2024,
                "financial_year": 2024,
                "document_type": "10-K",
                "source_file": "Tesla_2024_10k.pdf",
                "source_pages": [35, 36],
                "page_number": 35,
                "section_header": "MD&A",
                "token_count": 690,
                "text": "Automotive segment revenues were $82,419 million in 2024. Energy storage deployments increased 125% driven by Megapack utility installations."
            },
            {
                "chunk_id": "jpmorgan_2024_p50_c004",
                "company": "JPMorgan",
                "document_year": 2024,
                "financial_year": 2024,
                "document_type": "10-K",
                "source_file": "jpMorgan_2024.pdf",
                "source_pages": [50],
                "page_number": 50,
                "section_header": "Financial Statements",
                "token_count": 750,
                "text": "Net interest income was $89.7 billion, up 34% driven by higher market rates and loan portfolio growth across consumer banking and commercial lending."
            }
        ]

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_01_model_loads_successfully(self):
        """1. Embedding model loads successfully without exceptions."""
        self.assertIsNotNone(self.embedder.model)

    def test_02_embedding_dimension_consistent(self):
        """2. Embedding dimension matches configured 768."""
        vec = self.embedder.encode_query("Financial revenue growth")
        self.assertEqual(vec.shape[1], 768)

    def test_03_number_of_embeddings_equals_chunks(self):
        """3. Number of generated embeddings equals number of input chunks."""
        embeddings = self.embedder.encode_chunks(self.test_chunks, show_progress=False)
        self.assertEqual(len(embeddings), len(self.test_chunks))

    def test_04_no_missing_embeddings(self):
        """4. No NaN, Inf, or all-zero embeddings generated."""
        embeddings = self.embedder.encode_chunks(self.test_chunks, show_progress=False)
        self.assertFalse(np.isnan(embeddings).any())
        self.assertFalse(np.isinf(embeddings).any())
        # Check no row is entirely zeros
        row_sums = np.abs(embeddings).sum(axis=1)
        self.assertTrue((row_sums > 0).all())

    def test_05_embedding_vector_types_and_dimensions(self):
        """5. Embedding vectors have float32 dtype and exact shape (N, 768)."""
        embeddings = self.embedder.encode_chunks(self.test_chunks, show_progress=False)
        self.assertEqual(embeddings.dtype, np.float32)
        self.assertEqual(embeddings.shape, (4, 768))

    def test_06_l2_normalization_correct(self):
        """6. Normalized vectors have unit L2 norm (norm == 1.0 within floating point tolerance)."""
        embeddings = self.embedder.encode_chunks(self.test_chunks, show_progress=False)
        norms = np.linalg.norm(embeddings, axis=1)
        for norm in norms:
            self.assertAlmostEqual(norm, 1.0, places=5)

    def test_07_faiss_index_size_equals_embeddings(self):
        """7. FAISS index size (ntotal) equals number of added embeddings."""
        embeddings = self.embedder.encode_chunks(self.test_chunks, show_progress=False)
        store = FAISSVectorStore(self.config)
        store.add(embeddings, self.test_chunks)
        self.assertEqual(store.total_vectors, len(self.test_chunks))
        self.assertEqual(store.index.ntotal, 4)

    def test_08_vector_to_chunk_mapping_preserved(self):
        """8. Vector position ID maps deterministically to chunk_id and original metadata."""
        embeddings = self.embedder.encode_chunks(self.test_chunks, show_progress=False)
        store = FAISSVectorStore(self.config)
        store.add(embeddings, self.test_chunks)

        for idx, chunk in enumerate(self.test_chunks):
            meta = store.metadata[idx]
            self.assertEqual(meta["vector_id"], idx)
            self.assertEqual(meta["chunk_id"], chunk["chunk_id"])
            self.assertEqual(meta["company"], chunk["company"])
            self.assertEqual(meta["section_header"], chunk["section_header"])

    def test_09_search_returns_exact_k_results(self):
        """9. Search returns exactly k results when enough documents exist."""
        embeddings = self.embedder.encode_chunks(self.test_chunks, show_progress=False)
        store = FAISSVectorStore(self.config)
        store.add(embeddings, self.test_chunks)

        engine = SemanticSearchEngine(vector_store=store, embedder=self.embedder, config=self.config)
        results = engine.search("iPhone smartphone sales", k=2)
        self.assertEqual(len(results), 2)

    def test_10_search_results_contain_valid_metadata(self):
        """10. Search results contain rank, score, chunk_id, company, section, and text."""
        embeddings = self.embedder.encode_chunks(self.test_chunks, show_progress=False)
        store = FAISSVectorStore(self.config)
        store.add(embeddings, self.test_chunks)

        engine = SemanticSearchEngine(vector_store=store, embedder=self.embedder, config=self.config)
        results = engine.search("cloud cybersecurity breaches", k=1)
        self.assertEqual(len(results), 1)
        r = results[0]

        self.assertEqual(r["rank"], 1)
        self.assertIsInstance(r["score"], float)
        self.assertEqual(r["company"], "Microsoft")
        self.assertEqual(r["section_header"], "Risk Factors")
        self.assertIn("cybersecurity", r["text"])

    def test_11_search_is_deterministic(self):
        """11. Identical queries on unchanged index return identical rankings and scores."""
        embeddings = self.embedder.encode_chunks(self.test_chunks, show_progress=False)
        store = FAISSVectorStore(self.config)
        store.add(embeddings, self.test_chunks)

        engine = SemanticSearchEngine(vector_store=store, embedder=self.embedder, config=self.config)
        query = "banking interest rates"
        run1 = engine.search(query, k=3)
        run2 = engine.search(query, k=3)

        self.assertEqual(len(run1), len(run2))
        for r1, r2 in zip(run1, run2):
            self.assertEqual(r1["chunk_id"], r2["chunk_id"])
            self.assertAlmostEqual(r1["score"], r2["score"], places=6)

    def test_12_saved_faiss_index_reloads(self):
        """12. Saved FAISS index can be reloaded without corruption."""
        embeddings = self.embedder.encode_chunks(self.test_chunks, show_progress=False)
        store = FAISSVectorStore(self.config)
        store.add(embeddings, self.test_chunks)
        store.save(self.temp_dir)

        reloaded = FAISSVectorStore.load(self.temp_dir)
        self.assertEqual(reloaded.total_vectors, store.total_vectors)
        self.assertEqual(reloaded.dimension, store.dimension)

    def test_13_saved_metadata_reloads(self):
        """13. Saved metadata records reload with identical length and keys."""
        embeddings = self.embedder.encode_chunks(self.test_chunks, show_progress=False)
        store = FAISSVectorStore(self.config)
        store.add(embeddings, self.test_chunks)
        store.save(self.temp_dir)

        reloaded = FAISSVectorStore.load(self.temp_dir)
        self.assertEqual(len(reloaded.metadata), len(self.test_chunks))
        self.assertEqual(reloaded.metadata[0]["chunk_id"], "apple_2025_p1_c001")

    def test_14_query_search_works_after_reload(self):
        """14. Query search against reloaded vector store produces identical high-scoring results."""
        embeddings = self.embedder.encode_chunks(self.test_chunks, show_progress=False)
        store = FAISSVectorStore(self.config)
        store.add(embeddings, self.test_chunks)
        store.save(self.temp_dir)

        reloaded = FAISSVectorStore.load(self.temp_dir)
        engine = SemanticSearchEngine(vector_store=reloaded, embedder=self.embedder, config=self.config)

        res = engine.search("automotive vehicle deliveries Megapack", k=1)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["company"], "Tesla")
        self.assertGreater(res[0]["score"], 0.5)

    def test_15_corpus_vector_store_integrity(self):
        """15. Rebuilt corpus vector store in data/vector_store has full 1:1 integrity."""
        corpus_store_dir = os.path.join(_src_dir, "..", "data", "vector_store")
        index_path = os.path.join(corpus_store_dir, "index.faiss")
        if not os.path.exists(index_path):
            self.skipTest("Corpus vector store not yet built")

        store = FAISSVectorStore.load(corpus_store_dir)
        self.assertEqual(store.dimension, 768)
        self.assertGreater(store.total_vectors, 0)
        self.assertEqual(store.total_vectors, len(store.metadata))

        # Check metadata ordering and uniqueness
        chunk_ids = [m["chunk_id"] for m in store.metadata]
        self.assertEqual(len(chunk_ids), len(set(chunk_ids)))
        self.assertEqual(store.metadata[0]["vector_id"], 0)
        self.assertEqual(store.metadata[-1]["vector_id"], store.total_vectors - 1)


if __name__ == "__main__":
    unittest.main()
