"""
FAISS Vector Store & Metadata Provenance Engine
===============================================
Financial Document Intelligence & Analysis System (Stage 3: Embeddings + Vector Indexing)

Implements exact nearest-neighbor vector indexing using FAISS IndexFlatIP.
Guarantees strict 1:1 mapping between vector indices and chunk provenance metadata.
"""

import os
import json
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import faiss

try:
    from embeddings.config import EmbeddingConfig
except ImportError:
    from src.embeddings.config import EmbeddingConfig


class FAISSVectorStore:
    """
    Persistent FAISS vector store with IndexFlatIP index and
    exact 1:1 vector-position-to-chunk metadata tracking.
    """

    def __init__(self, config: Optional[EmbeddingConfig] = None):
        self.config = config or EmbeddingConfig()
        self.dimension = self.config.embedding_dimension
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.dimension)
        self.metadata: List[Dict[str, Any]] = []

    @property
    def total_vectors(self) -> int:
        """Return total number of indexed vectors."""
        return self.index.ntotal

    def add(
        self,
        vectors: np.ndarray,
        metadata: List[Dict[str, Any]]
    ) -> None:
        """
        Add embedding vectors and their corresponding metadata records to the store.

        Args:
            vectors: np.ndarray of shape (N, dimension) with dtype float32.
            metadata: List of N metadata dictionaries matching vector order.
        """
        if len(vectors) != len(metadata):
            raise ValueError(
                f"Mismatch between vectors count ({len(vectors)}) "
                f"and metadata count ({len(metadata)})"
            )

        if len(vectors) == 0:
            return

        if vectors.dtype != np.float32:
            vectors = vectors.astype(np.float32)

        if not vectors.flags["C_CONTIGUOUS"]:
            vectors = np.ascontiguousarray(vectors)

        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Vector dimension {vectors.shape[1]} does not match "
                f"store dimension {self.dimension}"
            )

        start_idx = self.total_vectors

        # Add vectors to FAISS index
        self.index.add(vectors)

        # Record metadata preserving contiguous vector_id mapping
        for offset, meta in enumerate(metadata):
            meta_copy = dict(meta)
            meta_copy["vector_id"] = start_idx + offset
            self.metadata.append(meta_copy)

    def search(
        self,
        query_vector: np.ndarray,
        k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Execute dense cosine similarity search for a query vector.

        Args:
            query_vector: np.ndarray of shape (1, dimension) or (dimension,).
            k: Top-k candidates to retrieve (default: config.default_top_k).

        Returns:
            Ranked list of result dictionaries containing scores and full chunk metadata.
        """
        if self.total_vectors == 0:
            return []

        top_k = k or self.config.default_top_k
        top_k = min(top_k, self.total_vectors)

        # Ensure correct shape and dtype
        q = np.asarray(query_vector, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if not q.flags["C_CONTIGUOUS"]:
            q = np.ascontiguousarray(q)

        scores, indices = self.index.search(q, top_k)

        results: List[Dict[str, Any]] = []
        for rank, (score, vec_id) in enumerate(zip(scores[0], indices[0]), start=1):
            if vec_id == -1 or vec_id >= len(self.metadata):
                continue
            meta = self.metadata[vec_id]
            res = {
                "rank": rank,
                "score": float(score),
                "vector_id": int(vec_id),
                "chunk_id": meta.get("chunk_id", ""),
                "company": meta.get("company", ""),
                "document_year": meta.get("document_year", 0),
                "financial_year": meta.get("financial_year", 0),
                "document_type": meta.get("document_type", "10-K"),
                "source_file": meta.get("source_file", ""),
                "source_pages": meta.get("source_pages", []),
                "page_number": meta.get("page_number", 1),
                "section_header": meta.get("section_header", ""),
                "token_count": meta.get("token_count", 0),
                "text": meta.get("text", "")
            }
            results.append(res)

        return results

    def save(self, directory: Optional[str] = None) -> Dict[str, str]:
        """
        Persist FAISS index, metadata records, and configuration to disk.

        Args:
            directory: Target output directory (default: config.output_dir).

        Returns:
            Dictionary of saved artifact paths.
        """
        target_dir = directory or self.config.output_dir
        os.makedirs(target_dir, exist_ok=True)

        index_path = os.path.join(target_dir, "index.faiss")
        metadata_path = os.path.join(target_dir, "metadata.jsonl")
        config_path = os.path.join(target_dir, "embedding_config.json")

        # 1. Write binary FAISS index
        faiss.write_index(self.index, index_path)

        # 2. Write metadata JSONL
        with open(metadata_path, "w", encoding="utf-8") as f:
            for item in self.metadata:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        # 3. Write configuration
        self.config.save(config_path)

        return {
            "index_path": index_path,
            "metadata_path": metadata_path,
            "config_path": config_path
        }

    @classmethod
    def load(cls, directory: str) -> "FAISSVectorStore":
        """
        Load an existing vector store, FAISS index, metadata, and configuration from disk.

        Args:
            directory: Directory containing index.faiss, metadata.jsonl, and embedding_config.json.

        Returns:
            Reconstructed FAISSVectorStore instance.
        """
        index_path = os.path.join(directory, "index.faiss")
        metadata_path = os.path.join(directory, "metadata.jsonl")
        config_path = os.path.join(directory, "embedding_config.json")

        if not os.path.exists(index_path):
            raise FileNotFoundError(f"FAISS index not found at: {index_path}")
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found at: {metadata_path}")

        # Load or reconstruct config
        if os.path.exists(config_path):
            config = EmbeddingConfig.load(config_path)
        else:
            config = EmbeddingConfig()

        store = cls(config=config)

        # Load binary FAISS index
        store.index = faiss.read_index(index_path)
        store.dimension = store.index.d

        # Load metadata JSONL
        store.metadata = []
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    store.metadata.append(json.loads(line))

        # Integrity assertion
        if store.index.ntotal != len(store.metadata):
            raise ValueError(
                f"Data inconsistency: FAISS index has {store.index.ntotal} vectors, "
                f"but metadata file has {len(store.metadata)} records."
            )

        return store
