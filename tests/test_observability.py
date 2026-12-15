"""
Unit Tests for Stage 9: Observability, Query Tracing & Audit Logging
====================================================================
Validates:
  - QueryTracer step-level timing measurement
  - QueryTrace schema and serialization
  - MetricsLogger latency distribution calculations (mean, median, P95)
  - AuditLogger append-only persistence and trace reading
"""

import os
import sys
import time
import tempfile
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from observability.trace_types import QueryTrace, TimingBreakdown
from observability.query_tracer import QueryTracer
from observability.metrics_logger import MetricsLogger
from observability.audit_logger import AuditLogger


class TestObservability(unittest.TestCase):

    def test_query_tracer_measures_timing(self):
        """Verifies QueryTracer records step times and total execution time."""
        tracer = QueryTracer(query_id="TR_01", query="What was Apple's net sales in 2023?")

        with tracer.measure("retrieval_ms"):
            time.sleep(0.01)  # sleep 10ms

        tracer.record_understanding(company="Apple", financial_year=2023, intent="factual_qa")
        tracer.record_retrieval(dense_top_k=10, bm25_top_k=10, hybrid_top_k=10, reranked_top_k=5)
        tracer.record_evidence(chunk_ids=["chunk_a1", "chunk_a2"], pages=[32])
        tracer.record_output(status="success", answer="Net sales were $383,285 million.", citations_count=1)

        trace = tracer.finish()

        self.assertEqual(trace.trace_id, "TR_01")
        self.assertEqual(trace.understanding.company, "Apple")
        self.assertEqual(trace.retrieval.reranked_top_k, 5)
        self.assertEqual(trace.evidence.evidence_count, 2)
        self.assertTrue(trace.timing.retrieval_ms >= 5.0)
        self.assertTrue(trace.timing.total_ms >= trace.timing.retrieval_ms)

        d = trace.to_dict()
        self.assertEqual(d["trace_id"], "TR_01")
        self.assertIn("retrieval_ms", d["timing"])

    def test_metrics_logger_latency_distributions(self):
        """Verifies MetricsLogger aggregates mean, median, and P95 latency."""
        logger = MetricsLogger()

        for lat in [10.0, 20.0, 30.0, 40.0, 50.0]:
            t = QueryTrace(trace_id=f"t_{lat}")
            t.timing.retrieval_ms = lat
            t.timing.total_ms = lat + 5.0
            logger.log_trace(t)

        dists = logger.get_latency_distributions()
        self.assertIn("retrieval_ms", dists)
        self.assertEqual(dists["retrieval_ms"]["mean_ms"], 30.0)
        self.assertEqual(dists["retrieval_ms"]["median_ms"], 30.0)
        self.assertEqual(dists["retrieval_ms"]["p95_ms"], 50.0)

    def test_audit_logger_write_and_read(self):
        """Verifies AuditLogger writes traces to disk and reads them back."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            audit = AuditLogger(log_dir=tmp_dir)
            t = QueryTrace(trace_id="AUDIT_01", query="Test audit query")
            t.timing.total_ms = 45.2

            log_path = audit.log_trace(t)
            self.assertTrue(os.path.exists(log_path))

            recent = audit.read_recent_traces(limit=10)
            self.assertEqual(len(recent), 1)
            self.assertEqual(recent[0]["trace_id"], "AUDIT_01")
            self.assertEqual(recent[0]["query"], "Test audit query")


if __name__ == "__main__":
    unittest.main()
