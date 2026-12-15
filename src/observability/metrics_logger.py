"""
Metrics Logger & Latency Aggregator (Stage 9)
============================================
Tracks and aggregates component-level latencies and throughput across query executions:
  - Component-level statistics (query processing, retrieval, reranking, analytics, generation)
  - Mean, Median, P95 distributions
  - Total latency profiles
"""

import math
from typing import List, Dict, Any, Optional

try:
    from observability.trace_types import QueryTrace
    from evaluation.metrics import EvaluationMetrics
except ImportError:
    from src.observability.trace_types import QueryTrace
    from src.evaluation.metrics import EvaluationMetrics


class MetricsLogger:
    """
    In-memory aggregator for query traces and latency profiles.
    """

    def __init__(self):
        self.traces: List[QueryTrace] = []

    def log_trace(self, trace: QueryTrace) -> None:
        """Appends a completed trace to the logger."""
        self.traces.append(trace)

    def get_latency_distributions(self) -> Dict[str, Dict[str, float]]:
        """
        Computes Mean, Median, and P95 for each tracked component stage.
        """
        if not self.traces:
            return {}

        stages = [
            "query_processing_ms",
            "retrieval_ms",
            "reranking_ms",
            "evidence_ms",
            "analytics_ms",
            "intelligence_ms",
            "risk_analysis_ms",
            "generation_ms",
            "total_ms"
        ]

        summary: Dict[str, Dict[str, float]] = {}
        for stage in stages:
            values = [getattr(t.timing, stage) for t in self.traces if getattr(t.timing, stage, 0.0) > 0.0]
            if values:
                summary[stage] = EvaluationMetrics.calculate_latency_stats(values)
            else:
                summary[stage] = {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}

        return summary

    def get_throughput_summary(self) -> Dict[str, Any]:
        """Returns total traces, successful queries, and error rates."""
        total = len(self.traces)
        if total == 0:
            return {"total_queries": 0, "success_rate_pct": 0.0, "error_count": 0}

        successful = sum(1 for t in self.traces if t.output.status == "success")
        success_rate = round((successful / total) * 100.0, 2)

        return {
            "total_queries": total,
            "successful_queries": successful,
            "failed_queries": total - successful,
            "success_rate_pct": success_rate
        }

    def clear(self) -> None:
        """Resets tracked traces."""
        self.traces.clear()
