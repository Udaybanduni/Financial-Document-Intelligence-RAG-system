"""
Query Execution Tracer (Stage 9)
================================
Context manager and lifecycle tracer for measuring execution latency and assembling
structured QueryTrace records:
  - Step-level timing contexts
  - Granular stage tracing (understanding, retrieval, evidence, analytics, intelligence, generation)
  - Non-invasive instrumentation
"""

import time
import uuid
import logging
from contextlib import contextmanager
from typing import Optional, Dict, Any, Generator

try:
    from observability.trace_types import (
        QueryTrace,
        TimingBreakdown,
        QueryUnderstandingTrace,
        RetrievalTrace,
        EvidenceTrace,
        OutputTrace
    )
except ImportError:
    from src.observability.trace_types import (
        QueryTrace,
        TimingBreakdown,
        QueryUnderstandingTrace,
        RetrievalTrace,
        EvidenceTrace,
        OutputTrace
    )

logger = logging.getLogger(__name__)


class QueryTracer:
    """
    Manages active query tracing and component-level latency measurements.
    """

    def __init__(self, query_id: Optional[str] = None, query: str = ""):
        self.trace_id = query_id or str(uuid.uuid4())[:8]
        self.trace = QueryTrace(
            trace_id=self.trace_id,
            timestamp=time.time(),
            query=query
        )
        self._start_time = time.perf_counter()

    @contextmanager
    def measure(self, stage_name: str) -> Generator[None, None, None]:
        """
        Context manager measuring execution time of a specific processing step.
        Supported stage_name keys:
          'query_processing_ms', 'retrieval_ms', 'reranking_ms', 'evidence_ms',
          'analytics_ms', 'intelligence_ms', 'risk_analysis_ms', 'generation_ms'
        """
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if hasattr(self.trace.timing, stage_name):
                setattr(self.trace.timing, stage_name, elapsed_ms)
            else:
                self.trace.metadata[stage_name] = elapsed_ms

    def record_understanding(
        self,
        intent: Optional[str] = None,
        company: Optional[str] = None,
        companies: Optional[list] = None,
        financial_year: Optional[int] = None,
        document_year: Optional[int] = None,
        metric: Optional[str] = None
    ) -> None:
        """Records query parsing and intent metadata."""
        self.trace.understanding.intent = intent
        self.trace.understanding.company = company
        if companies:
            self.trace.understanding.companies = list(companies)
        self.trace.understanding.financial_year = financial_year
        self.trace.understanding.document_year = document_year
        self.trace.understanding.metric = metric

    def record_retrieval(
        self,
        dense_top_k: int = 0,
        bm25_top_k: int = 0,
        hybrid_top_k: int = 0,
        reranked_top_k: int = 0
    ) -> None:
        """Records candidate counts across retrieval stages."""
        self.trace.retrieval.dense_top_k = dense_top_k
        self.trace.retrieval.bm25_top_k = bm25_top_k
        self.trace.retrieval.hybrid_top_k = hybrid_top_k
        self.trace.retrieval.reranked_top_k = reranked_top_k

    def record_evidence(
        self,
        chunk_ids: list,
        source_files: Optional[list] = None,
        pages: Optional[list] = None,
        sections: Optional[list] = None
    ) -> None:
        """Records evidence chunks and provenance."""
        self.trace.evidence.evidence_count = len(chunk_ids)
        self.trace.evidence.chunk_ids = list(chunk_ids)
        if source_files:
            self.trace.evidence.source_files = list(set(source_files))
        if pages:
            self.trace.evidence.pages = sorted(list(set(pages)))
        if sections:
            self.trace.evidence.sections = list(set(sections))

    def record_output(
        self,
        status: str = "success",
        answer: Optional[str] = None,
        citations_count: int = 0,
        calculation_records_count: int = 0,
        signals_count: int = 0,
        patterns_count: int = 0
    ) -> None:
        """Records query output attributes."""
        self.trace.output.status = status
        if answer:
            self.trace.output.answer_preview = answer[:150]
        self.trace.output.citations_count = citations_count
        self.trace.output.calculation_records_count = calculation_records_count
        self.trace.output.signals_count = signals_count
        self.trace.output.patterns_count = patterns_count

    def finish(self) -> QueryTrace:
        """Finalizes total execution time and returns the completed trace."""
        self.trace.timing.total_ms = round((time.perf_counter() - self._start_time) * 1000.0, 2)
        return self.trace
