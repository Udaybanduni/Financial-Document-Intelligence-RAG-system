"""
Retrieval Pipeline Integration Module for Financial RAG (Stage 5)
=================================================================
Orchestrates:
  Query Understanding → Metadata Filtering → Hybrid Retrieval (BGE+BM25)
  → Reciprocal Rank Fusion (RRF) → Cross-Encoder Reranking
  → Final Evidence Set with full provenance.

Reuses frozen Stage 4 retrieval engines without any modification.
"""

import os
import sys
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Union

# Ensure src is on sys.path
_current_dir = os.path.dirname(os.path.abspath(__file__))
_src_dir = os.path.abspath(os.path.join(_current_dir, ".."))
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

try:
    from retrieval.hybrid_retriever import HybridRetriever
    from retrieval.reranker import FinancialReranker
    from rag.query_processor import FinancialQueryProcessor, ParsedQuery
    from rag.metadata_filter import MetadataFilterManager, RetrievalFilters
except ImportError:
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.retrieval.reranker import FinancialReranker
    from src.rag.query_processor import FinancialQueryProcessor, ParsedQuery
    from src.rag.metadata_filter import MetadataFilterManager, RetrievalFilters

logger = logging.getLogger(__name__)


@dataclass
class RAGRetrieverConfig:
    """Configurable hyperparameters for Financial RAG retrieval."""
    dense_top_k: int = 20
    bm25_top_k: int = 20
    rrf_top_k: int = 30
    rerank_top_n: int = 15
    final_evidence_count: int = 5
    rrf_alpha: float = 0.5
    min_fallback_results: int = 1


class FinancialRAGRetriever:
    """
    End-to-end retriever orchestrator for Stage 5 Financial QA.
    """

    def __init__(
        self,
        hybrid_retriever: Optional[HybridRetriever] = None,
        reranker: Optional[FinancialReranker] = None,
        query_processor: Optional[FinancialQueryProcessor] = None,
        config: Optional[RAGRetrieverConfig] = None
    ):
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.query_processor = query_processor or FinancialQueryProcessor()
        self.config = config or RAGRetrieverConfig()

    @classmethod
    def load(
        cls,
        vector_store_dir: str = "data/vector_store",
        corpus_path: str = "data/chunks/all_chunks.jsonl",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        config: Optional[RAGRetrieverConfig] = None
    ) -> "FinancialRAGRetriever":
        """
        Factory method loading frozen Stage 4 hybrid retriever and reranker.
        """
        cfg = config or RAGRetrieverConfig()
        hybrid = HybridRetriever.load(
            vector_store_dir=vector_store_dir,
            corpus_path=corpus_path,
            default_alpha=cfg.rrf_alpha
        )
        reranker = FinancialReranker(model_name=reranker_model)
        processor = FinancialQueryProcessor()
        return cls(
            hybrid_retriever=hybrid,
            reranker=reranker,
            query_processor=processor,
            config=cfg
        )

    def retrieve(
        self,
        query: Union[str, ParsedQuery]
    ) -> tuple[List[Dict[str, Any]], RetrievalFilters, ParsedQuery]:
        """
        Execute filtered hybrid retrieval followed by cross-encoder reranking.

        Returns:
            Tuple of:
              - final_evidence: list of top ranked evidence chunk dicts
              - active_filters: metadata filters applied during search
              - parsed_query: structured query representation
        """
        if isinstance(query, str):
            parsed = self.query_processor.parse(query)
        else:
            parsed = query

        if not parsed.raw_query or not parsed.raw_query.strip():
            return [], RetrievalFilters(), parsed

        initial_filters = MetadataFilterManager.build_filters(parsed)

        # 1. Execute Hybrid Retrieval with Controlled Fallback
        def retrieval_wrapper(query: str, filter_company=None, filter_year=None, filter_section=None):
            if not self.hybrid_retriever:
                return []
            return self.hybrid_retriever.retrieve(
                query=query,
                k=self.config.rrf_top_k,
                alpha=self.config.rrf_alpha,
                filter_company=filter_company,
                filter_year=filter_year,
                filter_section=filter_section
            )

        hybrid_candidates, active_filters = MetadataFilterManager.execute_with_fallback(
            retrieval_fn=retrieval_wrapper,
            query=parsed.raw_query,
            initial_filters=initial_filters,
            min_results=self.config.min_fallback_results
        )

        if not hybrid_candidates:
            return [], active_filters, parsed

        # 2. Cross-Encoder Reranking
        if self.reranker:
            reranked_candidates = self.reranker.rerank(
                query=parsed.raw_query,
                candidates=hybrid_candidates,
                top_n=self.config.rerank_top_n
            )
        else:
            reranked_candidates = hybrid_candidates

        # 3. Take Final Evidence Set
        final_evidence = reranked_candidates[: self.config.final_evidence_count]

        # Ensure all required traceability fields are explicitly present
        for rank, item in enumerate(final_evidence, start=1):
            item["evidence_rank"] = rank
            if "rerank_score" not in item:
                item["rerank_score"] = item.get("score")

        return final_evidence, active_filters, parsed
