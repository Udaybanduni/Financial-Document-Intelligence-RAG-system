"""
Hybrid Dense + BM25 Retrieval Engine with Reciprocal Rank Fusion (RRF)
======================================================================
Combines BAAI/bge-base-en-v1.5 FAISS dense cosine retrieval with
lexical BM25Okapi retrieval using configurable Reciprocal Rank Fusion (RRF).

Formula:
    RRF(d) = alpha / (rrf_k + rank_dense(d)) + (1 - alpha) / (rrf_k + rank_bm25(d))

Preserves:
    - retrieved_by: ["dense"], ["bm25"], or ["dense", "bm25"]
    - dense_score, dense_rank
    - bm25_score, bm25_rank
    - rrf_score, final rank
    - full chunk metadata and source traceability
"""

import os
import logging
from typing import List, Dict, Any, Optional

try:
    from embeddings.search import SemanticSearchEngine
    from embeddings.vector_store import FAISSVectorStore
    from embeddings.embedder import FinancialEmbedder
    from retrieval.bm25_retriever import BM25Retriever
except ImportError:
    from src.embeddings.search import SemanticSearchEngine
    from src.embeddings.vector_store import FAISSVectorStore
    from src.embeddings.embedder import FinancialEmbedder
    from src.retrieval.bm25_retriever import BM25Retriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Hybrid retriever fusing dense vector search and sparse BM25 lexical search via RRF.
    """

    def __init__(
        self,
        dense_engine: Optional[SemanticSearchEngine] = None,
        bm25_retriever: Optional[BM25Retriever] = None,
        default_alpha: float = 0.5,
        rrf_k: int = 60
    ):
        self.dense_engine = dense_engine
        self.bm25_retriever = bm25_retriever
        self.default_alpha = default_alpha
        self.rrf_k = rrf_k

    @classmethod
    def load(
        cls,
        vector_store_dir: str = "data/vector_store",
        corpus_path: str = "data/chunks/all_chunks.jsonl",
        default_alpha: float = 0.5,
        rrf_k: int = 60
    ) -> "HybridRetriever":
        """Factory method initializing both dense and BM25 search engines."""
        dense_engine = SemanticSearchEngine.load_from_dir(vector_store_dir)
        bm25_retriever = BM25Retriever(corpus_path=corpus_path)
        return cls(
            dense_engine=dense_engine,
            bm25_retriever=bm25_retriever,
            default_alpha=default_alpha,
            rrf_k=rrf_k
        )

    def retrieve(
        self,
        query: str,
        k: int = 5,
        fetch_k: Optional[int] = None,
        alpha: Optional[float] = None,
        filter_company: Optional[str] = None,
        filter_section: Optional[str] = None,
        filter_year: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Execute hybrid retrieval combining dense and BM25 results with Reciprocal Rank Fusion.

        Args:
            query: User's retrieval query string.
            k: Final number of ranked results to return.
            fetch_k: Number of candidates to retrieve from each retriever before fusion.
            alpha: Weight for dense rank (1.0 = pure dense, 0.0 = pure BM25, 0.5 = balanced).
            filter_company: Optional company filter.
            filter_section: Optional section filter.
            filter_year: Optional year filter.

        Returns:
            List of fused, rank-ordered chunk dictionaries.
        """
        if not query or not query.strip():
            return []

        fusion_alpha = alpha if alpha is not None else self.default_alpha
        if not (0.0 <= fusion_alpha <= 1.0):
            raise ValueError(f"alpha must be between 0.0 and 1.0, got {fusion_alpha}")

        # Determine candidate fetch depth
        cand_k = fetch_k or max(k * 4, 30)

        # 1. Retrieve Dense Candidates
        dense_results: List[Dict[str, Any]] = []
        if self.dense_engine and fusion_alpha > 0.0:
            dense_results = self.dense_engine.search(
                query=query,
                k=cand_k,
                filter_company=filter_company,
                filter_section=filter_section,
                filter_year=filter_year
            )

        # 2. Retrieve BM25 Candidates
        bm25_results: List[Dict[str, Any]] = []
        if self.bm25_retriever and fusion_alpha < 1.0:
            bm25_results = self.bm25_retriever.search(
                query=query,
                k=cand_k,
                filter_company=filter_company,
                filter_section=filter_section,
                filter_year=filter_year
            )

        # 3. Fuse with Reciprocal Rank Fusion (RRF)
        # Dictionary mapping chunk_id -> fused candidate entry
        fused_candidates: Dict[str, Dict[str, Any]] = {}

        # Ingest Dense Results
        for rank_idx, item in enumerate(dense_results, start=1):
            cid = item["chunk_id"]
            dense_score = item.get("score")
            fused_candidates[cid] = {
                "chunk_id": cid,
                "dense_rank": rank_idx,
                "dense_score": round(float(dense_score), 6) if dense_score is not None else None,
                "bm25_rank": None,
                "bm25_score": None,
                "retrieved_by": ["dense"],
                "company": item.get("company"),
                "document_year": item.get("document_year"),
                "financial_year": item.get("financial_year"),
                "document_type": item.get("document_type", "10-K"),
                "source_file": item.get("source_file"),
                "source_pages": item.get("source_pages"),
                "page_number": item.get("page_number"),
                "section_header": item.get("section_header"),
                "token_count": item.get("token_count"),
                "text": item.get("text", "")
            }

        # Ingest BM25 Results
        for rank_idx, item in enumerate(bm25_results, start=1):
            cid = item["chunk_id"]
            bm25_score = item.get("score")

            if cid in fused_candidates:
                # Chunk was retrieved by BOTH dense and bm25
                entry = fused_candidates[cid]
                entry["bm25_rank"] = rank_idx
                entry["bm25_score"] = round(float(bm25_score), 6) if bm25_score is not None else None
                entry["retrieved_by"] = ["dense", "bm25"]
            else:
                # Chunk was retrieved by BM25 only
                fused_candidates[cid] = {
                    "chunk_id": cid,
                    "dense_rank": None,
                    "dense_score": None,
                    "bm25_rank": rank_idx,
                    "bm25_score": round(float(bm25_score), 6) if bm25_score is not None else None,
                    "retrieved_by": ["bm25"],
                    "company": item.get("company"),
                    "document_year": item.get("document_year"),
                    "financial_year": item.get("financial_year"),
                    "document_type": item.get("document_type", "10-K"),
                    "source_file": item.get("source_file"),
                    "source_pages": item.get("source_pages"),
                    "page_number": item.get("page_number"),
                    "section_header": item.get("section_header"),
                    "token_count": item.get("token_count"),
                    "text": item.get("text", "")
                }

        # 4. Compute RRF Scores
        for cid, cand in fused_candidates.items():
            dense_contrib = 0.0
            if cand["dense_rank"] is not None:
                dense_contrib = fusion_alpha / (self.rrf_k + cand["dense_rank"])

            bm25_contrib = 0.0
            if cand["bm25_rank"] is not None:
                bm25_contrib = (1.0 - fusion_alpha) / (self.rrf_k + cand["bm25_rank"])

            rrf_score = dense_contrib + bm25_contrib
            cand["rrf_score"] = round(float(rrf_score), 8)
            cand["score"] = cand["rrf_score"]

        # 5. Sort deterministically by descending RRF score, with chunk_id tie-breaker
        sorted_candidates = sorted(
            fused_candidates.values(),
            key=lambda x: (-x["rrf_score"], x["chunk_id"])
        )

        # 6. Assign final sequential ranks
        final_results: List[Dict[str, Any]] = []
        for rank, cand in enumerate(sorted_candidates[:k], start=1):
            cand["rank"] = rank
            final_results.append(cand)

        return final_results
