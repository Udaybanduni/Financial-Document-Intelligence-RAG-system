"""
Financial BM25 Retrieval Engine
===============================
Deterministic lexical search engine implementing BM25Okapi over the
validated 13,390 financial chunk corpus with financial token preservation.
"""

import os
import json
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi

try:
    from retrieval.tokenizer import FinancialBM25Tokenizer
except ImportError:
    from src.retrieval.tokenizer import FinancialBM25Tokenizer

logger = logging.getLogger(__name__)


class BM25Retriever:
    """
    BM25Okapi lexical retrieval engine for SEC Form 10-K filings.
    """

    def __init__(
        self,
        corpus_path: Optional[str] = None,
        tokenizer: Optional[FinancialBM25Tokenizer] = None,
        k1: float = 1.5,
        b: float = 0.75
    ):
        self.corpus_path = corpus_path or os.path.join("data", "chunks", "all_chunks.jsonl")
        self.tokenizer = tokenizer or FinancialBM25Tokenizer()
        self.k1 = k1
        self.b = b

        self.chunks: List[Dict[str, Any]] = []
        self.tokenized_corpus: List[List[str]] = []
        self.bm25: Optional[BM25Okapi] = None
        self._chunk_id_to_idx: Dict[str, int] = {}

        self._build_index()

    def _build_index(self):
        """Load corpus from JSONL and initialize BM25Okapi index."""
        if not os.path.exists(self.corpus_path):
            raise FileNotFoundError(f"Corpus file not found: {self.corpus_path}")

        self.chunks = []
        self.tokenized_corpus = []
        self._chunk_id_to_idx = {}

        with open(self.corpus_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                self.chunks.append(record)
                cid = record.get("chunk_id", f"chunk_{idx}")
                self._chunk_id_to_idx[cid] = idx

                # Tokenize text while preserving financial tokens
                text = record.get("text", "")
                tokens = self.tokenizer.tokenize(text)
                self.tokenized_corpus.append(tokens)

        # Initialize BM25Okapi
        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)
        logger.info(f"Built BM25 index over {len(self.chunks)} chunks.")

    @property
    def total_chunks(self) -> int:
        """Total number of indexed chunks."""
        return len(self.chunks)

    def search(
        self,
        query: str,
        k: int = 5,
        filter_company: Optional[str] = None,
        filter_section: Optional[str] = None,
        filter_year: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Execute deterministic BM25 search for a given natural language or numerical query.

        Args:
            query: Query string.
            k: Top-k documents to return.
            filter_company: Optional company filter.
            filter_section: Optional section header substring filter.
            filter_year: Optional document/financial year filter.

        Returns:
            Ranked list of chunk dictionaries with scores, rank, metadata, and retrieved_by.
        """
        if not query or not query.strip():
            return []

        query_tokens = self.tokenizer.tokenize(query)
        if not query_tokens:
            return []

        # Compute deterministic BM25 scores
        scores = self.bm25.get_scores(query_tokens)

        # Sort indices deterministically by descending score, then ascending index for tie-breaking
        # Negative scores for descending sort, original index for stable deterministic tie-breaker
        sorted_indices = sorted(range(len(scores)), key=lambda i: (-scores[i], i))

        results: List[Dict[str, Any]] = []
        rank = 1

        for idx in sorted_indices:
            score = float(scores[idx])
            # Only consider documents with positive lexical overlap
            if score <= 0.0:
                break

            chunk = self.chunks[idx]

            # Apply filters if provided
            if filter_company and chunk.get("company", "").lower() != filter_company.lower():
                continue
            if filter_year and chunk.get("document_year") != filter_year and chunk.get("financial_year") != filter_year:
                continue
            if filter_section and filter_section.lower() not in chunk.get("section_header", "").lower():
                continue

            # Return standardized format
            res_item = {
                "chunk_id": chunk["chunk_id"],
                "score": round(score, 6),
                "bm25_score": round(score, 6),
                "rank": rank,
                "bm25_rank": rank,
                "company": chunk.get("company"),
                "document_year": chunk.get("document_year"),
                "financial_year": chunk.get("financial_year"),
                "document_type": chunk.get("document_type", "10-K"),
                "source_file": chunk.get("source_file"),
                "source_pages": chunk.get("source_pages"),
                "page_number": chunk.get("page_number", chunk.get("source_pages", [None])[0] if chunk.get("source_pages") else None),
                "section_header": chunk.get("section_header"),
                "token_count": chunk.get("token_count"),
                "text": chunk.get("text", ""),
                "retrieved_by": ["bm25"]
            }
            results.append(res_item)
            rank += 1

            if len(results) >= k:
                break

        return results
