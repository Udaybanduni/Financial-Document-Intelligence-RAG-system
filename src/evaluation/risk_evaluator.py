"""
Stage 8 Risk Intelligence Evaluator (Stage 9)
==============================================
Evaluates the Stage 8 Risk & Trend Intelligence Layer:
  - Atomic Signals: Revenue contraction, margin compression, operating income contraction,
                    operating loss expansion/downturn, net income contraction/loss expansion/downturn,
                    operating cash flow contraction, negative cash flow, cash conversion deficit,
                    reinvestment overhang, growth volatility
  - Persistence Dynamics: Emerging, Persistent, Accelerating deterioration, Moderating deterioration,
                          Resolved to recovery, Insufficient history
  - Composite Patterns: Triple-statement contraction, Margin squeeze compound,
                        Profit-cash disconnect, Cost stickiness deleveraging
  - Severity Tiers: Deterministic signal-aggregation categories (Tier 1, Tier 2, Tier 3)
  - Critical Edge Cases & Guards:
      * CCR Guard: NI > 0 valid, NI <= 0 undefined (no deficit signal)
      * Volatility Guard: k < 3 intervals -> insufficient_sample_size
      * Non-consecutive fiscal intervals -> insufficient_history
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


class RiskEvaluator:
    """
    Evaluates Stage 8 atomic signal detection, temporal persistence, composite patterns, and cohort benchmarking.
    """

    def __init__(self, risk_engine: Optional[Any] = None):
        self.risk_engine = risk_engine

    def evaluate_case(
        self,
        case: BenchmarkCase,
        actual_risk_result: Optional[Union[Dict[str, Any], Any]] = None
    ) -> EvaluationResult:
        """
        Evaluates a single Stage 8 risk intelligence benchmark case.
        """
        t0 = time.perf_counter()
        res_dict: Dict[str, Any] = {}

        if actual_risk_result is not None:
            res_dict = (
                actual_risk_result.to_dict()
                if hasattr(actual_risk_result, "to_dict")
                else actual_risk_result
            )
        elif self.risk_engine is not None and hasattr(self.risk_engine, "analyze"):
            try:
                res = self.risk_engine.analyze(case.query)
                res_dict = res.to_dict() if hasattr(res, "to_dict") else res
            except Exception as e:
                return EvaluationResult(
                    case_id=case.id,
                    category="risk",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.SYSTEM_ERROR,
                    error_message=f"Exception during risk intelligence execution: {e}"
                )
        else:
            return EvaluationResult(
                case_id=case.id,
                category="risk",
                query=case.query,
                status="FAIL",
                error_type=EvaluationErrorType.SYSTEM_ERROR,
                error_message="No actual_risk_result or risk_engine provided."
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 1. Edge Case Guards (CCR & Volatility & Insufficient History)
        if case.expected_status in ["undefined_negative_earnings_base", "undefined_zero_earnings_base", "insufficient_sample_size", "insufficient_history"]:
            actual_status = (
                res_dict.get("cash_conversion_status") or
                res_dict.get("status") or
                res_dict.get("persistence_type") or ""
            ).lower()
            exp_status = case.expected_status.lower()

            # Check if CCR record or summary has expected status
            if exp_status in actual_status or actual_status == exp_status:
                return EvaluationResult(
                    case_id=case.id,
                    category="risk",
                    query=case.query,
                    status="PASS",
                    expected=case.expected_status,
                    actual=actual_status,
                    latency_ms=latency_ms
                )
            # Check within profiles
            profiles = res_dict.get("company_profiles", {})
            for prof in profiles.values():
                cc_s = prof.get("cash_conversion_status", "").lower()
                if exp_status in cc_s:
                    return EvaluationResult(
                        case_id=case.id,
                        category="risk",
                        query=case.query,
                        status="PASS",
                        expected=case.expected_status,
                        actual=cc_s,
                        latency_ms=latency_ms
                    )

            return EvaluationResult(
                case_id=case.id,
                category="risk",
                query=case.query,
                status="FAIL",
                error_type=EvaluationErrorType.ABSTENTION_ERROR,
                error_message=f"Expected guard status '{case.expected_status}', got '{actual_status}'.",
                expected=case.expected_status,
                actual=actual_status,
                latency_ms=latency_ms
            )

        # Extract active signals and patterns from result
        detected_signal_types: List[str] = []
        detected_composite_types: List[str] = []
        observed_tier: Optional[str] = None

        if "company_profiles" in res_dict:
            for comp_prof in res_dict["company_profiles"].values():
                for s in comp_prof.get("active_signals", []):
                    s_type = s.get("signal_type") if isinstance(s, dict) else getattr(s, "signal_type", None)
                    if s_type:
                        detected_signal_types.append(str(s_type).lower())
                for cp in comp_prof.get("composite_patterns", []):
                    c_type = cp.get("composite_type") if isinstance(cp, dict) else getattr(cp, "composite_type", None)
                    if c_type:
                        detected_composite_types.append(str(c_type).lower())
                tier = comp_prof.get("max_severity_tier")
                if tier:
                    observed_tier = str(tier).lower()
        else:
            # Direct signal list or persistence record
            if "active_signals" in res_dict:
                detected_signal_types = [str(s.get("signal_type")).lower() for s in res_dict["active_signals"]]
            if "composite_patterns" in res_dict:
                detected_composite_types = [str(cp.get("composite_type")).lower() for cp in res_dict["composite_patterns"]]
            if "max_severity_tier" in res_dict:
                observed_tier = str(res_dict["max_severity_tier"]).lower()
            if "signal_type" in res_dict:
                detected_signal_types.append(str(res_dict["signal_type"]).lower())
            if "persistence_type" in res_dict:
                res_p_type = str(res_dict["persistence_type"]).lower()
                detected_signal_types.append(res_p_type)

        # 2. Check Expected Signals
        if case.expected_signals:
            for exp_sig in case.expected_signals:
                clean_exp_s = exp_sig.lower().strip()
                if not any(clean_exp_s in ds for ds in detected_signal_types):
                    return EvaluationResult(
                        case_id=case.id,
                        category="risk",
                        query=case.query,
                        status="FAIL",
                        error_type=EvaluationErrorType.CALCULATION_ERROR,
                        error_message=f"Expected signal '{exp_sig}' not found in detected signals: {detected_signal_types}",
                        expected=case.expected_signals,
                        actual=detected_signal_types,
                        latency_ms=latency_ms
                    )

        # 3. Check Expected Composite Patterns
        if case.expected_patterns:
            for exp_cp in case.expected_patterns:
                clean_exp_cp = exp_cp.lower().strip()
                if not any(clean_exp_cp in dcp for dcp in detected_composite_types):
                    return EvaluationResult(
                        case_id=case.id,
                        category="risk",
                        query=case.query,
                        status="FAIL",
                        error_type=EvaluationErrorType.CALCULATION_ERROR,
                        error_message=f"Expected composite pattern '{exp_cp}' not detected: {detected_composite_types}",
                        expected=case.expected_patterns,
                        actual=detected_composite_types,
                        latency_ms=latency_ms
                    )

        # 4. Check Expected Severity Tier
        if case.expected_tier:
            clean_exp_tier = case.expected_tier.lower().strip()
            if not observed_tier or clean_exp_tier not in observed_tier:
                return EvaluationResult(
                    case_id=case.id,
                    category="risk",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.CALCULATION_ERROR,
                    error_message=f"Severity tier mismatch: expected '{clean_exp_tier}', got '{observed_tier}'.",
                    expected=clean_exp_tier,
                    actual=observed_tier,
                    latency_ms=latency_ms
                )

        return EvaluationResult(
            case_id=case.id,
            category="risk",
            query=case.query,
            status="PASS",
            expected={
                "signals": case.expected_signals,
                "patterns": case.expected_patterns,
                "tier": case.expected_tier
            },
            actual={
                "signals_count": len(detected_signal_types),
                "patterns_count": len(detected_composite_types),
                "tier": observed_tier
            },
            latency_ms=latency_ms,
            details=res_dict
        )

    def evaluate_batch(
        self,
        cases: List[BenchmarkCase],
        precomputed_results: Optional[Dict[str, Any]] = None
    ) -> EvaluatorCategorySummary:
        """
        Evaluates a batch of Stage 8 risk intelligence cases.
        """
        results: List[EvaluationResult] = []
        signal_correct = 0
        persistence_correct = 0
        composite_correct = 0
        edge_case_correct = 0

        for case in cases:
            res_data = precomputed_results.get(case.id) if precomputed_results else None
            res = self.evaluate_case(case, actual_risk_result=res_data)
            results.append(res)

            is_edge = case.expected_status in ["undefined_negative_earnings_base", "undefined_zero_earnings_base", "insufficient_sample_size", "insufficient_history"]
            if is_edge:
                if res.status == "PASS":
                    edge_case_correct += 1
            else:
                if res.status == "PASS":
                    if case.expected_signals:
                        signal_correct += 1
                    if case.expected_patterns:
                        composite_correct += 1
                    if "persist" in case.query.lower() or (case.expected_signals and any("persist" in s or "emerging" in s for s in case.expected_signals)):
                        persistence_correct += 1

        total_cases = len(cases)
        passed_cases = sum(1 for r in results if r.status == "PASS")
        failed_cases = total_cases - passed_cases

        sig_count = sum(1 for c in cases if c.expected_signals is not None) or 1
        comp_count = sum(1 for c in cases if c.expected_patterns is not None) or 1
        edge_count = sum(1 for c in cases if c.expected_status in ["undefined_negative_earnings_base", "undefined_zero_earnings_base", "insufficient_sample_size", "insufficient_history"]) or 1

        sig_acc = MetricSummary.compute("Signal_Detection_Accuracy", signal_correct, sig_count)
        comp_acc = MetricSummary.compute("Composite_Pattern_Accuracy", composite_correct, comp_count)
        edge_acc = MetricSummary.compute("Edge_Case_Correctness", edge_case_correct, edge_count)

        err_dist: Dict[str, int] = {}
        for r in results:
            if r.error_type:
                err_dist[r.error_type.value] = err_dist.get(r.error_type.value, 0) + 1

        acc_pct = round((passed_cases / total_cases) * 100.0, 2) if total_cases > 0 else 0.0

        return EvaluatorCategorySummary(
            category="risk",
            total_cases=total_cases,
            passed_cases=passed_cases,
            failed_cases=failed_cases,
            accuracy_pct=acc_pct,
            metrics={
                "Signal_Detection_Accuracy": sig_acc,
                "Composite_Pattern_Accuracy": comp_acc,
                "Edge_Case_Correctness": edge_acc
            },
            error_distribution=err_dist,
            results=results
        )
