"""
Embeddings & Vector Store Package
=================================
Financial Document Intelligence & Analysis System (Stage 3: Embeddings + Vector Indexing)

Provides dense text embedding generation, L2 normalization, FAISS IndexFlatIP
vector indexing, metadata mapping preservation, and dense semantic search.
"""

try:
    from embeddings.config import EmbeddingConfig
    from embeddings.embedder import FinancialEmbedder
    from embeddings.vector_store import FAISSVectorStore
    from embeddings.search import SemanticSearchEngine, semantic_search
    from embeddings.build_embeddings import build_embeddings_pipeline
except ImportError:
    from src.embeddings.config import EmbeddingConfig
    from src.embeddings.embedder import FinancialEmbedder
    from src.embeddings.vector_store import FAISSVectorStore
    from src.embeddings.search import SemanticSearchEngine, semantic_search
    from src.embeddings.build_embeddings import build_embeddings_pipeline

__all__ = [
    "EmbeddingConfig",
    "FinancialEmbedder",
    "FAISSVectorStore",
    "SemanticSearchEngine",
    "semantic_search",
    "build_embeddings_pipeline"
]
