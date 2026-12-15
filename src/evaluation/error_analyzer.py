"""
Evaluation Error Analyzer & Diagnostics (Stage 9)
=================================================
Aggregates, categorizes, and diagnoses failure cases across Stages 1-8:
  - Error taxonomy mapping (RETRIEVAL_ERROR, WRONG_COMPANY, WRONG_YEAR, etc.)
  - Per-category failure frequency distributions
  - Granular root-cause diagnosis without collapsing failures into generic 'FAIL'
  - Diagnostic serialization and failure drill-down
"""

import logging
from typing import List, Dict, Optional, Any

try:
    from evaluation.evaluation_types import (
        EvaluationResult,
        EvaluationErrorType,
        EvaluatorCategorySummary
    )
except ImportError:
    from src.evaluation.evaluation_types import (
        EvaluationResult,
        EvaluationErrorType,
        EvaluatorCategorySummary
    )

logger = logging.getLogger(__name__)


class ErrorAnalyzer:
    """
    Analyzes evaluation failures to provide granular diagnostic visibility.
    """

    @classmethod
    def aggregate_errors(cls, results: List[EvaluationResult]) -> Dict[str, Any]:
        """
        Builds a comprehensive diagnostic breakdown of all failed test cases.
        """
        failed_results = [r for r in results if r.status == "FAIL"]
        total_cases = len(results)
        total_failed = len(failed_results)

        # 1. Error type frequency
        error_type_counts: Dict[str, int] = {}
        for r in failed_results:
            key = r.error_type.value if r.error_type else "UNCLASSIFIED_ERROR"
            error_type_counts[key] = error_type_counts.get(key, 0) + 1

        # 2. Category error distribution
        category_counts: Dict[str, int] = {}
        for r in failed_results:
            category_counts[r.category] = category_counts.get(r.category, 0) + 1

        # 3. Granular failure records
        failure_records: List[Dict[str, Any]] = []
        for r in failed_results:
            record = {
                "case_id": r.case_id,
                "category": r.category,
                "query": r.query,
                "error_type": r.error_type.value if r.error_type else "UNCLASSIFIED_ERROR",
                "error_message": r.error_message,
                "expected": r.expected,
                "actual": r.actual,
                "latency_ms": r.latency_ms
            }
            failure_records.append(record)

        failure_rate_pct = round((total_failed / total_cases) * 100.0, 2) if total_cases > 0 else 0.0

        return {
            "total_evaluated": total_cases,
            "total_failed": total_failed,
            "failure_rate_pct": failure_rate_pct,
            "error_type_distribution": error_type_counts,
            "category_failure_distribution": category_counts,
            "failed_cases": failure_records
        }

    @classmethod
    def format_diagnostic_summary(cls, results: List[EvaluationResult]) -> str:
        """
        Returns a formatted markdown summary of errors.
        """
        analysis = cls.aggregate_errors(results)
        lines: List[str] = [
            "### Evaluation Error Distribution & Diagnostics",
            f"- Total Evaluated: {analysis['total_evaluated']}",
            f"- Total Failed: {analysis['total_failed']} ({analysis['failure_rate_pct']}%)",
            "",
            "#### Failures by Error Taxonomy:"
        ]

        if not analysis["error_type_distribution"]:
            lines.append("  (Zero failures recorded - 100% pass rate)")
        else:
            for err_type, count in analysis["error_type_distribution"].items():
                pct = round((count / analysis["total_failed"]) * 100.0, 1)
                lines.append(f"  - **{err_type}**: {count} cases ({pct}%)")

        lines.append("")
        lines.append("#### Failures by Pipeline Stage / Category:")
        if not analysis["category_failure_distribution"]:
            lines.append("  (Zero failures recorded across all stages)")
        else:
            for cat, count in analysis["category_failure_distribution"].items():
                lines.append(f"  - **{cat}**: {count} failed cases")

        return "\n".join(lines)
