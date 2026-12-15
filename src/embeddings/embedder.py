"""
Financial Embedder Module
=========================
Financial Document Intelligence & Analysis System (Stage 3: Embeddings + Vector Indexing)

Generates dense semantic vector embeddings for financial document chunks and
natural language search queries using pretrained transformer models (BAAI/bge-base-en-v1.5).
"""

import os
import sys
from typing import List, Dict, Any, Optional, Union
import numpy as np

try:
    from embeddings.config import EmbeddingConfig
except ImportError:
    from src.embeddings.config import EmbeddingConfig


class FinancialEmbedder:
    """
    Sentence transformer wrapper generating L2-normalized dense embeddings
    for financial document chunks and user retrieval queries.
    """

    def __init__(self, config: Optional[EmbeddingConfig] = None):
        self.config = config or EmbeddingConfig()
        self.device = self.config.resolve_device()
        self._model = None

    @property
    def model(self):
        """Lazy loader for SentenceTransformer model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(
                self.config.model_name,
                device=self.device
            )
        return self._model

    def encode_texts(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        show_progress: bool = True,
        normalize: Optional[bool] = None
    ) -> np.ndarray:
        """
        Encode a list of text strings into a 2D float32 numpy array of embeddings.

        Args:
            texts: List of text passages/chunks.
            batch_size: Batch size override (default: config.batch_size).
            show_progress: Display tqdm progress bar.
            normalize: If True, L2-normalize vectors to unit length.

        Returns:
            np.ndarray of shape (len(texts), embedding_dimension) with dtype float32.
        """
        if not texts:
            return np.empty((0, self.config.embedding_dimension), dtype=np.float32)

        bs = batch_size or self.config.batch_size
        do_norm = normalize if normalize is not None else self.config.normalize_embeddings

        import torch
        with torch.inference_mode():
            embeddings = self.model.encode(
                texts,
                batch_size=bs,
                show_progress_bar=show_progress,
                normalize_embeddings=do_norm,
                convert_to_numpy=True
            )

        # Ensure float32 contiguous array for FAISS compatibility
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

        # Validate dimensions
        if embeddings.shape[1] != self.config.embedding_dimension:
            raise ValueError(
                f"Model produced embeddings of dimension {embeddings.shape[1]}, "
                f"expected {self.config.embedding_dimension}"
            )

        return embeddings

    def encode_chunks(
        self,
        chunks: List[Dict[str, Any]],
        batch_size: Optional[int] = None,
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Extract text from chunk dictionaries and generate normalized embeddings.
        """
        texts = [c.get("text", "") for c in chunks]
        return self.encode_texts(
            texts=texts,
            batch_size=batch_size,
            show_progress=show_progress
        )

    def encode_queries(
        self,
        queries: List[str],
        add_instruction: bool = True
    ) -> np.ndarray:
        """
        Encode search queries, optionally prepending the BGE query instruction prefix.

        Args:
            queries: List of query strings.
            add_instruction: If True and instruction is configured, prepend it.

        Returns:
            np.ndarray of shape (len(queries), embedding_dimension) with dtype float32.
        """
        if not queries:
            return np.empty((0, self.config.embedding_dimension), dtype=np.float32)

        instruction = self.config.query_instruction if add_instruction else ""
        formatted_queries = [f"{instruction}{q.strip()}" if instruction else q.strip() for q in queries]

        return self.encode_texts(
            texts=formatted_queries,
            batch_size=len(formatted_queries),
            show_progress=False,
            normalize=True
        )

    def encode_query(self, query: str, add_instruction: bool = True) -> np.ndarray:
        """Convenience method to encode a single query string to (1, D) array."""
        return self.encode_queries([query], add_instruction=add_instruction)
