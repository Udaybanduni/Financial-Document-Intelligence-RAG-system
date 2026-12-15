"""
Chunking Package
================
Financial Document Intelligence & Analysis System (Stage 2: Chunking)

Provides structure-aware recursive chunking, BPE token counting,
metadata preservation, and reproducible corpus generation for SEC Form 10-K filings.
"""

try:
    from chunking.config import ChunkingConfig
    from chunking.tokenizer import FinancialTokenizer, get_tokenizer, count_tokens
    from chunking.recursive_splitter import recursive_split_text, split_sentences_financial
    from chunking.chunker import (
        DocumentChunk,
        StructureAwareChunker,
        chunk_document,
        chunk_file
    )
    from chunking.run_chunking import run_chunking_pipeline
except ImportError:
    from src.chunking.config import ChunkingConfig
    from src.chunking.tokenizer import FinancialTokenizer, get_tokenizer, count_tokens
    from src.chunking.recursive_splitter import recursive_split_text, split_sentences_financial
    from src.chunking.chunker import (
        DocumentChunk,
        StructureAwareChunker,
        chunk_document,
        chunk_file
    )
    from src.chunking.run_chunking import run_chunking_pipeline

__all__ = [
    "ChunkingConfig",
    "FinancialTokenizer",
    "get_tokenizer",
    "count_tokens",
    "recursive_split_text",
    "split_sentences_financial",
    "DocumentChunk",
    "StructureAwareChunker",
    "chunk_document",
    "chunk_file",
    "run_chunking_pipeline"
]
