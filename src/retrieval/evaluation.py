"""
Retrieval Evaluation Module
===========================
Executes deterministic comparative evaluation across:
  1. Dense Only (BAAI/bge-base-en-v1.5 + FAISS)
  2. BM25 Only (FinancialBM25Tokenizer + BM25Okapi)
  3. Hybrid / RRF (Reciprocal Rank Fusion alpha=0.5)
  4. Hybrid + Reranker (Hybrid RRF -> CrossEncoder reranker)

Covers revenue, operating income, cloud/AWS, gross margin, risk factors,
net interest income, segment info, financial statements, and exact numerical queries.
"""

import os
import json
import logging
from typing import List, Dict, Any, Optional

try:
    from embeddings.search import SemanticSearchEngine
    from retrieval.bm25_retriever import BM25Retriever
    from retrieval.hybrid_retriever import HybridRetriever
    from retrieval.reranker import FinancialReranker
except ImportError:
    from src.embeddings.search import SemanticSearchEngine
    from src.retrieval.bm25_retriever import BM25Retriever
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.retrieval.reranker import FinancialReranker

logger = logging.getLogger(__name__)

# Representative evaluation queries across 9 core financial categories
EVALUATION_QUERIES = [
    {
        "category": "revenue",
        "query": "Apple iPhone net sales and total products revenue"
    },
    {
        "category": "operating income",
        "query": "Alphabet operating income and Google Services operating margin"
    },
    {
        "category": "cloud/AWS revenue",
        "query": "Amazon AWS cloud computing segment revenue growth"
    },
    {
        "category": "gross margin",
        "query": "Microsoft Cloud gross margin percentage and Azure profitability"
    },
    {
        "category": "risk factors",
        "query": "Tesla cybersecurity attacks vehicle manufacturing and battery supply risks"
    },
    {
        "category": "net interest income",
        "query": "JPMorgan Chase net interest income and consumer banking loans"
    },
    {
        "category": "segment information",
        "query": "Nvidia Data Center compute and networking segment revenue"
    },
    {
        "category": "financial statement information",
        "query": "Consolidated Statements of Operations net income and diluted EPS table"
    },
    {
        "category": "specific financial terminology/numbers",
        "query": "$383,285 million net sales products services"
    }
]


def evaluate_retrievers(
    dense_engine: SemanticSearchEngine,
    bm25_retriever: BM25Retriever,
    hybrid_retriever: HybridRetriever,
    reranker: FinancialReranker,
    queries: Optional[List[Dict[str, str]]] = None,
    top_k: int = 3,
    rerank_top_n: int = 10
) -> Dict[str, Any]:
    """
    Run comparative retrieval evaluation across all 4 pipelines.
    """
    eval_queries = queries or EVALUATION_QUERIES
    results_by_query = []

    for item in eval_queries:
        cat = item["category"]
        q = item["query"]
        logger.info(f"Evaluating category '{cat}': \"{q}\"")

        # 1. Dense Only
        dense_raw = dense_engine.search(q, k=top_k)
        dense_results = [
            {
                "chunk_id": r["chunk_id"],
                "rank": r["rank"],
                "score": round(float(r["score"]), 4),
                "company": r.get("company"),
                "year": r.get("financial_year"),
                "section": r.get("section_header"),
                "page": r.get("page_number", r.get("source_pages", [None])[0] if r.get("source_pages") else None),
                "retrieved_by": ["dense"],
                "preview": r.get("text", "")[:120].replace("\n", " ").strip()
            }
            for r in dense_raw
        ]

        # 2. BM25 Only
        bm25_raw = bm25_retriever.search(q, k=top_k)
        bm25_results = [
            {
                "chunk_id": r["chunk_id"],
                "rank": r["rank"],
                "score": round(float(r["score"]), 4),
                "company": r.get("company"),
                "year": r.get("financial_year"),
                "section": r.get("section_header"),
                "page": r.get("page_number", r.get("source_pages", [None])[0] if r.get("source_pages") else None),
                "retrieved_by": ["bm25"],
                "preview": r.get("text", "")[:120].replace("\n", " ").strip()
            }
            for r in bm25_raw
        ]

        # 3. Hybrid / RRF
        hybrid_raw = hybrid_retriever.retrieve(q, k=top_k, fetch_k=rerank_top_n)
        hybrid_results = [
            {
                "chunk_id": r["chunk_id"],
                "rank": r["rank"],
                "score": round(float(r["rrf_score"]), 6),
                "rrf_score": round(float(r["rrf_score"]), 6),
                "dense_score": r.get("dense_score"),
                "dense_rank": r.get("dense_rank"),
                "bm25_score": r.get("bm25_score"),
                "bm25_rank": r.get("bm25_rank"),
                "company": r.get("company"),
                "year": r.get("financial_year"),
                "section": r.get("section_header"),
                "page": r.get("page_number"),
                "retrieved_by": r.get("retrieved_by"),
                "preview": r.get("text", "")[:120].replace("\n", " ").strip()
            }
            for r in hybrid_raw
        ]

        # 4. Hybrid + Reranking
        # Retrieve candidates for reranking
        candidates_to_rerank = hybrid_retriever.retrieve(q, k=rerank_top_n, fetch_k=rerank_top_n)
        reranked_raw = reranker.rerank(q, candidates_to_rerank, top_n=rerank_top_n, top_k=top_k)
        reranked_results = [
            {
                "chunk_id": r["chunk_id"],
                "rank": r["rank"],
                "score": round(float(r["rerank_score"]), 4),
                "rerank_score": round(float(r["rerank_score"]), 4),
                "original_rank": r.get("original_rank"),
                "company": r.get("company"),
                "year": r.get("financial_year"),
                "section": r.get("section_header"),
                "page": r.get("page_number"),
                "retrieved_by": r.get("retrieved_by"),
                "preview": r.get("text", "")[:120].replace("\n", " ").strip()
            }
            for r in reranked_raw
        ]

        # Overlap analysis between dense and bm25 top_k
        dense_ids = set(r["chunk_id"] for r in dense_results)
        bm25_ids = set(r["chunk_id"] for r in bm25_results)
        overlap = dense_ids.intersection(bm25_ids)
        jaccard = len(overlap) / len(dense_ids.union(bm25_ids)) if dense_ids.union(bm25_ids) else 0.0

        results_by_query.append({
            "category": cat,
            "query": q,
            "dense_only": dense_results,
            "bm25_only": bm25_results,
            "hybrid_rrf": hybrid_results,
            "hybrid_reranked": reranked_results,
            "dense_bm25_topk_overlap_count": len(overlap),
            "dense_bm25_jaccard": round(jaccard, 4)
        })

    summary = {
        "total_queries_evaluated": len(eval_queries),
        "top_k_evaluated": top_k,
        "rerank_candidates_n": rerank_top_n,
        "query_results": results_by_query
    }
    return summary
