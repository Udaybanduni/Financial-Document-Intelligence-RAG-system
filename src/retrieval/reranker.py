"""
Cross-Encoder Financial Reranker Module
=======================================
Specialized reranking engine using CrossEncoder architectures
(e.g., cross-encoder/ms-marco-MiniLM-L-6-v2) for deep semantic relevance scoring.

Reranks only the top-N candidate chunks produced by Hybrid / RRF retrieval,
preserving full metadata, chunk texts, and original retrieval provenance.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)


class FinancialReranker:
    """
    Cross-Encoder reranker scoring (query, chunk_text) pairs for top-N candidates.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "auto",
        max_length: int = 512,
        default_top_n: int = 20
    ):
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.default_top_n = default_top_n
        self._model = None

    @property
    def model(self):
        """Lazy loader for SentenceTransformer CrossEncoder."""
        if self._model is None:
            from sentence_transformers import CrossEncoder
            dev = self.device
            if dev == "auto":
                import torch
                dev = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Loading CrossEncoder model '{self.model_name}' on {dev}...")
            self._model = CrossEncoder(
                self.model_name,
                max_length=self.max_length,
                device=dev
            )
        return self._model

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_n: Optional[int] = None,
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Rerank candidate chunks using the CrossEncoder model.

        Args:
            query: User's search query.
            candidates: List of candidate chunk dicts (from Dense, BM25, or Hybrid/RRF).
            top_n: Number of top candidates to evaluate with the CrossEncoder (default: default_top_n).
            top_k: Final number of top reranked results to return (default: len of candidates evaluated).

        Returns:
            Reranked list of chunk dicts with 'rerank_score', 'original_rank', and updated 'rank'.
        """
        if not candidates or not query or not query.strip():
            return candidates or []

        # Slice top-N candidates for reranking
        n_eval = top_n if top_n is not None else self.default_top_n
        to_rerank = [dict(c) for c in candidates[:n_eval]]
        remaining = [dict(c) for c in candidates[n_eval:]]

        # Prepare (query, text) pairs
        pairs = [[query.strip(), c.get("text", "")] for c in to_rerank]

        # Compute Cross-Encoder scores
        scores = self.model.predict(pairs, show_progress_bar=False)

        # Attach rerank score and preserve original rank
        for i, cand in enumerate(to_rerank):
            cand["rerank_score"] = round(float(scores[i]), 6)
            cand["original_rank"] = cand.get("rank")
            cand["score"] = cand["rerank_score"]

        # Sort deterministically by descending rerank_score, with chunk_id tie-breaker
        reranked = sorted(to_rerank, key=lambda x: (-x["rerank_score"], x["chunk_id"]))

        # Re-assign final sequential ranks
        for rank, cand in enumerate(reranked, start=1):
            cand["rank"] = rank

        # If top_k requested, return only top_k
        if top_k is not None:
            return reranked[:top_k]

        return reranked
