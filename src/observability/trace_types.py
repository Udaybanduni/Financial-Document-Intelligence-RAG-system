"""
Observability Trace Schemas (Stage 9)
=====================================
Structured trace records for full query execution visibility:
  - Query identification & timestamp
  - Query understanding (entities, intents, years, metrics)
  - Retrieval pipeline metrics (dense, BM25, hybrid, reranked counts)
  - Evidence provenance (chunk IDs, source files, pages, sections)
  - Execution output (status, answer, citations, calculations, signals, patterns)
  - Granular step-by-step latency breakdown
"""

import time
import json
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any


@dataclass
class TimingBreakdown:
    """Component-level latency measurements in milliseconds."""
    query_processing_ms: float = 0.0
    retrieval_ms: float = 0.0
    reranking_ms: float = 0.0
    evidence_ms: float = 0.0
    analytics_ms: float = 0.0
    intelligence_ms: float = 0.0
    risk_analysis_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class QueryUnderstandingTrace:
    """Trace of query parsing and intent routing."""
    intent: Optional[str] = None
    company: Optional[str] = None
    companies: List[str] = field(default_factory=list)
    financial_year: Optional[int] = None
    document_year: Optional[int] = None
    metric: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalTrace:
    """Trace of multi-stage retrieval metrics."""
    dense_top_k: int = 0
    bm25_top_k: int = 0
    hybrid_top_k: int = 0
    reranked_top_k: int = 0

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


@dataclass
class EvidenceTrace:
    """Trace of retrieved chunks and source document provenance."""
    evidence_count: int = 0
    chunk_ids: List[str] = field(default_factory=list)
    source_files: List[str] = field(default_factory=list)
    pages: List[int] = field(default_factory=list)
    sections: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OutputTrace:
    """Trace of generated answer, calculations, and detected intelligence."""
    status: str = "success"
    answer_preview: Optional[str] = None
    citations_count: int = 0
    calculation_records_count: int = 0
    signals_count: int = 0
    patterns_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QueryTrace:
    """
    Comprehensive structured trace capturing an entire query execution lifecycle.
    """
    trace_id: str
    timestamp: float = field(default_factory=time.time)
    query: str = ""
    understanding: QueryUnderstandingTrace = field(default_factory=QueryUnderstandingTrace)
    retrieval: RetrievalTrace = field(default_factory=RetrievalTrace)
    evidence: EvidenceTrace = field(default_factory=EvidenceTrace)
    output: OutputTrace = field(default_factory=OutputTrace)
    timing: TimingBreakdown = field(default_factory=TimingBreakdown)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "timestamp": self.timestamp,
            "query": self.query,
            "understanding": self.understanding.to_dict(),
            "retrieval": self.retrieval.to_dict(),
            "evidence": self.evidence.to_dict(),
            "output": self.output.to_dict(),
            "timing": self.timing.to_dict(),
            "metadata": self.metadata
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)
