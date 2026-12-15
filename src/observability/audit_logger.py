"""
Audit Logger & Trace Persistence (Stage 9)
==========================================
Persists structured query traces and evaluation events to an append-only JSONL audit log:
  - Immutable historical audit trails
  - Reproducibility verification
  - Clean error and anomaly logging
"""

import os
import json
import time
import logging
from typing import Optional, List, Dict, Any

try:
    from observability.trace_types import QueryTrace
except ImportError:
    from src.observability.trace_types import QueryTrace

logger = logging.getLogger(__name__)

DEFAULT_AUDIT_LOG_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data", "audit_logs")
)


class AuditLogger:
    """
    Append-only audit logger for production and evaluation query traces.
    """

    def __init__(self, log_dir: Optional[str] = None):
        self.log_dir = log_dir or DEFAULT_AUDIT_LOG_DIR
        os.makedirs(self.log_dir, exist_ok=True)
        self.current_log_file = os.path.join(self.log_dir, "query_traces.jsonl")

    def log_trace(self, trace: QueryTrace) -> str:
        """
        Appends a QueryTrace record to the audit log. Returns the file path.
        """
        data = trace.to_dict()
        line = json.dumps(data, default=str) + "\n"
        with open(self.current_log_file, "a", encoding="utf-8") as f:
            f.write(line)
        return self.current_log_file

    def log_event(self, event_type: str, details: Dict[str, Any]) -> None:
        """
        Appends a discrete evaluation or lifecycle event.
        """
        event_record = {
            "timestamp": time.time(),
            "event_type": event_type,
            "details": details
        }
        line = json.dumps(event_record, default=str) + "\n"
        with open(self.current_log_file, "a", encoding="utf-8") as f:
            f.write(line)

    def read_recent_traces(self, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Reads the most recent traces from the audit log.
        """
        if not os.path.exists(self.current_log_file):
            return []

        traces: List[Dict[str, Any]] = []
        with open(self.current_log_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
            for line in lines[-limit:]:
                line_str = line.strip()
                if line_str:
                    try:
                        traces.append(json.loads(line_str))
                    except json.JSONDecodeError:
                        continue
        return traces
