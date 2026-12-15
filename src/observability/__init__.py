"""
Stage 9: Observability Package
==============================
Exports structured query tracers, metrics loggers, and audit persistence mechanisms.
"""

try:
    from observability.trace_types import (
        QueryTrace,
        TimingBreakdown,
        QueryUnderstandingTrace,
        RetrievalTrace,
        EvidenceTrace,
        OutputTrace
    )
    from observability.query_tracer import QueryTracer
    from observability.metrics_logger import MetricsLogger
    from observability.audit_logger import AuditLogger
except ImportError:
    from src.observability.trace_types import (
        QueryTrace,
        TimingBreakdown,
        QueryUnderstandingTrace,
        RetrievalTrace,
        EvidenceTrace,
        OutputTrace
    )
    from src.observability.query_tracer import QueryTracer
    from src.observability.metrics_logger import MetricsLogger
    from src.observability.audit_logger import AuditLogger

__all__ = [
    "QueryTrace",
    "TimingBreakdown",
    "QueryUnderstandingTrace",
    "RetrievalTrace",
    "EvidenceTrace",
    "OutputTrace",
    "QueryTracer",
    "MetricsLogger",
    "AuditLogger"
]
