"""
Embedding & Vector Store Configuration
======================================
Financial Document Intelligence & Analysis System (Stage 3: Embeddings + Vector Indexing)

Centralized configuration for embedding generation, BPE/token constraints,
FAISS vector indexing, L2 normalization, and similarity retrieval.
"""

from dataclasses import dataclass, asdict, field
from typing import Dict, Any, Optional
import json
import os


@dataclass
class EmbeddingConfig:
    """
    Configuration parameters for embedding generation and FAISS vector indexing.

    Attributes:
        model_name: Pretrained SentenceTransformer model identifier (default: "BAAI/bge-base-en-v1.5").
        embedding_dimension: Vector dimension of embeddings (default: 768 for bge-base).
        batch_size: Batch size for embedding generation (default: 64).
        normalize_embeddings: If True, L2-normalize vectors for cosine similarity (default: True).
        similarity_metric: Metric for similarity ("cosine" via IndexFlatIP on L2-normalized vectors).
        faiss_index_type: FAISS index class ("IndexFlatIP").
        device: Computation device ("cpu", "cuda", or "auto").
        query_instruction: Instruction prefix prepended to queries for asymmetric retrieval.
        input_chunk_file: Path to consolidated chunks JSONL (default: "data/chunks/all_chunks.jsonl").
        output_dir: Path to directory storing index.faiss and metadata.jsonl (default: "data/vector_store").
        default_top_k: Default number of top results returned during semantic search (default: 5).
    """
    model_name: str = "BAAI/bge-base-en-v1.5"
    embedding_dimension: int = 768
    batch_size: int = 64
    normalize_embeddings: bool = True
    similarity_metric: str = "cosine"
    faiss_index_type: str = "IndexFlatIP"
    device: str = "auto"
    query_instruction: str = "Represent this sentence for searching relevant passages: "
    input_chunk_file: str = "data/chunks/all_chunks.jsonl"
    output_dir: str = "data/vector_store"
    default_top_k: int = 5

    def __post_init__(self):
        """Validate parameter ranges and options."""
        if self.embedding_dimension <= 0:
            raise ValueError(f"embedding_dimension must be positive, got {self.embedding_dimension}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.default_top_k <= 0:
            raise ValueError(f"default_top_k must be positive, got {self.default_top_k}")
        if self.faiss_index_type != "IndexFlatIP":
            raise ValueError(f"Currently supported faiss_index_type is 'IndexFlatIP', got {self.faiss_index_type}")

    def resolve_device(self) -> str:
        """Resolve 'auto' device to 'cuda' if available else 'cpu'."""
        if self.device == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return self.device

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EmbeddingConfig":
        """Instantiate configuration from dictionary."""
        valid_keys = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    def save(self, filepath: str) -> None:
        """Save configuration to JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> "EmbeddingConfig":
        """Load configuration from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
