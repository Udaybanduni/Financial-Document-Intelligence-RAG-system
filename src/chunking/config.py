"""
Chunking Configuration Module
=============================
Financial Document Intelligence & Analysis System (Stage 2: Chunking)

Provides centralized, reproducible, and verifiable configuration settings
for structure-aware recursive chunking across SEC Form 10-K filings.
"""

from dataclasses import dataclass, asdict, field
from typing import Dict, Any, Optional, List
import json
import os


@dataclass
class ChunkingConfig:
    """
    Configuration parameters for structure-aware recursive chunking.

    Attributes:
        target_chunk_size: Ideal target token count per chunk (default: 700).
        max_chunk_size: Strict upper token limit before a split is forced (default: 800).
        min_chunk_size: Minimum token threshold below which trailing fragments are
                        merged into preceding chunks within the same section (default: 100).
        chunk_overlap: Number of tokens overlapping between adjacent chunks (default: 100).
        tokenizer_name: BPE tokenizer encoding name (default: "cl100k_base").
        preserve_section_boundaries: If True, chunks never cross SEC section boundaries (default: True).
        input_dir: Base directory containing processed JSON files (default: "data/processed").
        output_dir: Base directory for storing generated chunk datasets (default: "data/chunks").
        min_content_chars: Minimum character length to qualify as a valid non-empty chunk (default: 20).
        separators: Priority list of structural separators for recursive splitting.
    """
    target_chunk_size: int = 350
    max_chunk_size: int = 400
    min_chunk_size: int = 60
    chunk_overlap: int = 60
    tokenizer_name: str = "cl100k_base"
    preserve_section_boundaries: bool = True
    input_dir: str = "data/processed"
    output_dir: str = "data/chunks"
    min_content_chars: int = 20
    separators: List[str] = field(default_factory=lambda: ["\n\n", "\n", "SENTENCE", " ", ""])
    max_bge_tokens: int = 500
    bge_model_name: str = "BAAI/bge-base-en-v1.5"
    enable_bge_safety_guard: bool = True

    def __post_init__(self):
        """Validate parameter consistency."""
        if self.target_chunk_size <= 0:
            raise ValueError(f"target_chunk_size must be positive, got {self.target_chunk_size}")
        if self.max_chunk_size < self.target_chunk_size:
            raise ValueError(
                f"max_chunk_size ({self.max_chunk_size}) cannot be less than "
                f"target_chunk_size ({self.target_chunk_size})"
            )
        if self.chunk_overlap < 0:
            raise ValueError(f"chunk_overlap cannot be negative, got {self.chunk_overlap}")
        if self.chunk_overlap >= self.target_chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be strictly less than "
                f"target_chunk_size ({self.target_chunk_size})"
            )
        if self.min_chunk_size < 0:
            raise ValueError(f"min_chunk_size cannot be negative, got {self.min_chunk_size}")
        if self.min_chunk_size > self.target_chunk_size:
            raise ValueError(
                f"min_chunk_size ({self.min_chunk_size}) cannot exceed "
                f"target_chunk_size ({self.target_chunk_size})"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChunkingConfig":
        """Instantiate configuration from a dictionary."""
        valid_keys = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    def save(self, filepath: str) -> None:
        """Persist configuration to a JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> "ChunkingConfig":
        """Load configuration from a JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
