"""
Stage 7 Financial Intelligence Evaluator (Stage 9)
===================================================
Evaluates the Stage 7 Multi-Year / Multi-Company Intelligence Layer:
  - Trend Categories: sustained_growth, sustained_decline, stable_plateau, growth_slowdown,
                      turnaround_recovery, downturn_reversal, cyclical_mixed, insufficient_data
  - Pattern Categories: margin expansion/contraction, operating leverage (positive/negative),
                        topline-bottomline divergence, R&D intensity, cash conversion alignment
  - Multi-year alignment & consecutive interval AAGR
  - Company isolation and non-leakage
  - Missing-year and insufficient-history behavior
  - Standardized error classification (INSUFFICIENT_HISTORY, CALCULATION_ERROR, WRONG_COMPANY)
"""

import time
import logging
from typing import List, Dict, Optional, Any, Union

try:
    from evaluation.evaluation_types import (
        BenchmarkCase,
        EvaluationResult,
        EvaluationErrorType,
        EvaluatorCategorySummary,
        MetricSummary
    )
    from evaluation.metrics import EvaluationMetrics
except ImportError:
    from src.evaluation.evaluation_types import (
        BenchmarkCase,
        EvaluationResult,
        EvaluationErrorType,
        EvaluatorCategorySummary,
        MetricSummary
    )
    from src.evaluation.metrics import EvaluationMetrics

logger = logging.getLogger(__name__)


class IntelligenceEvaluator:
    """
    Evaluates Stage 7 multi-year trend analysis, financial patterns, and cross-company benchmarking.
    """

    def __init__(self, intelligence_engine: Optional[Any] = None):
        self.intelligence_engine = intelligence_engine

    def evaluate_case(
        self,
        case: BenchmarkCase,
        actual_intelligence_result: Optional[Union[Dict[str, Any], Any]] = None
    ) -> EvaluationResult:
        """
        Evaluates a single Stage 7 benchmark case.
        """
        t0 = time.perf_counter()
        res_dict: Dict[str, Any] = {}

        if actual_intelligence_result is not None:
            res_dict = (
                actual_intelligence_result.to_dict()
                if hasattr(actual_intelligence_result, "to_dict")
                else actual_intelligence_result
            )
        elif self.intelligence_engine is not None and hasattr(self.intelligence_engine, "analyze"):
            try:
                res = self.intelligence_engine.analyze(case.query)
                res_dict = res.to_dict() if hasattr(res, "to_dict") else res
            except Exception as e:
                return EvaluationResult(
                    case_id=case.id,
                    category="intelligence",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.SYSTEM_ERROR,
                    error_message=f"Exception during intelligence analysis: {e}"
                )
        else:
            return EvaluationResult(
                case_id=case.id,
                category="intelligence",
                query=case.query,
                status="FAIL",
                error_type=EvaluationErrorType.SYSTEM_ERROR,
                error_message="No actual_intelligence_result or intelligence_engine provided."
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 1. Evaluate Insufficient History / Abstention
        if case.expected_status in ["insufficient_evidence", "insufficient_data", "abstain"]:
            traj = str(res_dict.get("trajectory", "")).lower()
            status_val = str(res_dict.get("status", "")).lower()
            if "insufficient" in traj or "insufficient" in status_val or res_dict.get("abstained"):
                return EvaluationResult(
                    case_id=case.id,
                    category="intelligence",
                    query=case.query,
                    status="PASS",
                    expected=case.expected_status,
                    actual=traj or status_val,
                    latency_ms=latency_ms
                )
            return EvaluationResult(
                case_id=case.id,
                category="intelligence",
                query=case.query,
                status="FAIL",
                error_type=EvaluationErrorType.INSUFFICIENT_HISTORY,
                error_message=f"Expected insufficient history/data, but got trajectory: '{traj}'",
                expected=case.expected_status,
                actual=traj,
                latency_ms=latency_ms
            )

        # 2. Evaluate Trend Classification
        if case.expected_value is not None:
            expected_traj = str(case.expected_value).lower().strip()
            # Trajectory can be in "trajectory", "trend_classification", or nested
            actual_traj = str(
                res_dict.get("trajectory") or
                res_dict.get("trend_classification") or
                res_dict.get("classification") or ""
            ).lower().strip()

            if expected_traj not in actual_traj and actual_traj not in expected_traj:
                return EvaluationResult(
                    case_id=case.id,
                    category="intelligence",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.CALCULATION_ERROR,
                    error_message=f"Trend classification mismatch: expected '{expected_traj}', got '{actual_traj}'.",
                    expected=expected_traj,
                    actual=actual_traj,
                    latency_ms=latency_ms
                )

        # 3. Evaluate Patterns
        if case.expected_patterns:
            detected_patterns = [
                p.get("pattern_type", "").lower() if isinstance(p, dict) else str(p).lower()
                for p in res_dict.get("patterns", [])
            ]
            for exp_p in case.expected_patterns:
                clean_exp_p = exp_p.lower().strip()
                if not any(clean_exp_p in dp for dp in detected_patterns):
                    return EvaluationResult(
                        case_id=case.id,
                        category="intelligence",
                        query=case.query,
                        status="FAIL",
                        error_type=EvaluationErrorType.CALCULATION_ERROR,
                        error_message=f"Expected pattern '{exp_p}' not found in detected patterns: {detected_patterns}",
                        expected=case.expected_patterns,
                        actual=detected_patterns,
                        latency_ms=latency_ms
                    )

        # 4. Company Isolation
        if case.company:
            comp_lower = case.company.lower()
            res_comp = str(res_dict.get("company", "")).lower()
            if res_comp and res_comp != comp_lower:
                return EvaluationResult(
                    case_id=case.id,
                    category="intelligence",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.WRONG_COMPANY,
                    error_message=f"Company isolation breach: expected '{case.company}', result attributed to '{res_comp}'.",
                    expected=case.company,
                    actual=res_comp,
                    latency_ms=latency_ms
                )

        return EvaluationResult(
            case_id=case.id,
            category="intelligence",
            query=case.query,
            status="PASS",
            expected={"trajectory": case.expected_value, "patterns": case.expected_patterns},
            actual={"result": res_dict.get("trajectory") or res_dict.get("status")},
            latency_ms=latency_ms,
            details=res_dict
        )

    def evaluate_batch(
        self,
        cases: List[BenchmarkCase],
        precomputed_results: Optional[Dict[str, Any]] = None
    ) -> EvaluatorCategorySummary:
        """
        Evaluates a batch of Stage 7 intelligence cases.
        """
        results: List[EvaluationResult] = []
        trend_correct = 0
        pattern_correct = 0
        alignment_correct = 0

        for case in cases:
            res_data = precomputed_results.get(case.id) if precomputed_results else None
            res = self.evaluate_case(case, actual_intelligence_result=res_data)
            results.append(res)

            if res.status == "PASS":
                alignment_correct += 1
                if case.expected_value:
                    trend_correct += 1
                if case.expected_patterns:
                    pattern_correct += 1

        total_cases = len(cases)
        passed_cases = sum(1 for r in results if r.status == "PASS")
        failed_cases = total_cases - passed_cases

        trend_count = sum(1 for c in cases if c.expected_value is not None) or 1
        pattern_count = sum(1 for c in cases if c.expected_patterns is not None) or 1

        trend_acc = MetricSummary.compute("Trend_Classification_Accuracy", trend_correct, trend_count)
        pattern_acc = MetricSummary.compute("Pattern_Detection_Accuracy", pattern_correct, pattern_count)
        align_acc = MetricSummary.compute("Benchmark_Alignment", alignment_correct, total_cases)

        err_dist: Dict[str, int] = {}
        for r in results:
            if r.error_type:
                err_dist[r.error_type.value] = err_dist.get(r.error_type.value, 0) + 1

        acc_pct = round((passed_cases / total_cases) * 100.0, 2) if total_cases > 0 else 0.0

        return EvaluatorCategorySummary(
            category="intelligence",
            total_cases=total_cases,
            passed_cases=passed_cases,
            failed_cases=failed_cases,
            accuracy_pct=acc_pct,
            metrics={
                "Trend_Classification_Accuracy": trend_acc,
                "Pattern_Detection_Accuracy": pattern_acc,
                "Benchmark_Alignment": align_acc
            },
            error_distribution=err_dist,
            results=results
        )
