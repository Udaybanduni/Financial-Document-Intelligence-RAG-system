"""
Dense Semantic Search Engine
============================
Financial Document Intelligence & Analysis System (Stage 3: Embeddings + Vector Indexing)

Provides unified, end-to-end dense semantic search over SEC Form 10-K filings
using query embedding, L2 normalization, FAISS cosine retrieval, and metadata attribution.
"""

import os
import sys
from typing import List, Dict, Any, Optional

try:
    from embeddings.config import EmbeddingConfig
    from embeddings.embedder import FinancialEmbedder
    from embeddings.vector_store import FAISSVectorStore
except ImportError:
    from src.embeddings.config import EmbeddingConfig
    from src.embeddings.embedder import FinancialEmbedder
    from src.embeddings.vector_store import FAISSVectorStore


class SemanticSearchEngine:
    """
    End-to-end dense retrieval search engine.
    """

    def __init__(
        self,
        vector_store: Optional[FAISSVectorStore] = None,
        embedder: Optional[FinancialEmbedder] = None,
        config: Optional[EmbeddingConfig] = None
    ):
        self.config = config or EmbeddingConfig()
        self.embedder = embedder or FinancialEmbedder(self.config)
        self.vector_store = vector_store or FAISSVectorStore(self.config)

    @classmethod
    def load_from_dir(cls, directory: str) -> "SemanticSearchEngine":
        """
        Load search engine directly from a persisted vector store directory.
        """
        vector_store = FAISSVectorStore.load(directory)
        embedder = FinancialEmbedder(vector_store.config)
        return cls(vector_store=vector_store, embedder=embedder, config=vector_store.config)

    def search(
        self,
        query: str,
        k: Optional[int] = None,
        filter_company: Optional[str] = None,
        filter_section: Optional[str] = None,
        filter_year: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Execute dense semantic retrieval for a natural language query.

        Args:
            query: User's financial query string.
            k: Number of top results to return (default: config.default_top_k).
            filter_company: Optional company name to restrict candidates.
            filter_section: Optional SEC section substring to restrict candidates.
            filter_year: Optional document/financial year to restrict candidates.

        Returns:
            Ranked list of result dictionaries with cosine similarity scores and chunk provenance.
        """
        if not query or not query.strip():
            return []

        top_k = k or self.config.default_top_k

        # If filters are applied, over-fetch to ensure sufficient matches after filtering
        fetch_k = top_k * 4 if (filter_company or filter_section or filter_year) else top_k

        # 1. Generate normalized query embedding with BGE query instruction
        q_vec = self.embedder.encode_query(query.strip(), add_instruction=True)

        # 2. Search FAISS index
        raw_results = self.vector_store.search(q_vec, k=fetch_k)

        # 3. Apply optional metadata filters
        filtered_results: List[Dict[str, Any]] = []
        for r in raw_results:
            if filter_company and r.get("company", "").lower() != filter_company.lower():
                continue
            if filter_year and r.get("document_year") != filter_year and r.get("financial_year") != filter_year:
                continue
            if filter_section and filter_section.lower() not in r.get("section_header", "").lower():
                continue
            filtered_results.append(r)
            if len(filtered_results) >= top_k:
                break

        # Re-index ranks
        for i, r in enumerate(filtered_results, start=1):
            r["rank"] = i

        return filtered_results


def semantic_search(
    query: str,
    vector_store_dir: str = "data/vector_store",
    k: int = 5
) -> List[Dict[str, Any]]:
    """
    Convenience function to perform semantic search against a persisted vector store directory.
    """
    engine = SemanticSearchEngine.load_from_dir(vector_store_dir)
    return engine.search(query, k=k)
