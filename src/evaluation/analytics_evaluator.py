"""
Deterministic Financial Analytics Evaluator (Stage 9)
=====================================================
Evaluates Stage 6 Deterministic Analytics against benchmark expectations:
  - Operations: Revenue YoY, Absolute change, Margins (Gross, Operating, Net), CAGR, Multi-company
  - Edge cases: Zero denominator, near-zero revenue, negative earnings, polarity flips, CAGR non-positive guard
  - Refusal & Error handling: Incompatible units, unresolved units, missing evidence
  - Numerical tolerance checks (floating-point tolerance, not brittle string equality)
  - Unit fidelity and provenance preservation
"""

import math
import time
import logging
from typing import List, Dict, Optional, Any, Tuple, Union

try:
    from evaluation.evaluation_types import (
        BenchmarkCase,
        EvaluationResult,
        EvaluationErrorType,
        EvaluatorCategorySummary,
        MetricSummary,
        DEFAULT_EVALUATION_TOLERANCES
    )
    from evaluation.metrics import EvaluationMetrics
    from analytics.calculator import DeterministicAnalyticsCalculator, CalculationRecord
except ImportError:
    from src.evaluation.evaluation_types import (
        BenchmarkCase,
        EvaluationResult,
        EvaluationErrorType,
        EvaluatorCategorySummary,
        MetricSummary,
        DEFAULT_EVALUATION_TOLERANCES
    )
    from src.evaluation.metrics import EvaluationMetrics
    from src.analytics.calculator import DeterministicAnalyticsCalculator, CalculationRecord

logger = logging.getLogger(__name__)


class AnalyticsEvaluator:
    """
    Evaluator for Stage 6 financial arithmetic, margin formulas, and series analytics.
    """

    def __init__(self, analytics_engine: Optional[Any] = None):
        self.analytics_engine = analytics_engine

    def evaluate_case(
        self,
        case: BenchmarkCase,
        actual_record: Optional[Union[CalculationRecord, Dict[str, Any]]] = None,
        raised_exception: Optional[Exception] = None
    ) -> EvaluationResult:
        """
        Evaluates a single analytics test case.
        """
        t0 = time.perf_counter()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        is_refusal_expected = case.expected_status in ["refusal", "abstain", "error", "insufficient_evidence"]

        # 1. Refusal / Guard Evaluation
        if is_refusal_expected:
            if raised_exception is not None:
                # Engine or calculator appropriately raised expected exception
                return EvaluationResult(
                    case_id=case.id,
                    category="analytics",
                    query=case.query,
                    status="PASS",
                    expected="refusal_or_exception",
                    actual=f"refused_with_{type(raised_exception).__name__}",
                    latency_ms=latency_ms,
                    details={"exception": str(raised_exception)}
                )
            if actual_record is not None:
                rec_dict = actual_record.to_dict() if hasattr(actual_record, "to_dict") else actual_record
                status_field = rec_dict.get("status", "")
                if status_field in ["refusal", "error", "insufficient_evidence"]:
                    return EvaluationResult(
                        case_id=case.id,
                        category="analytics",
                        query=case.query,
                        status="PASS",
                        expected="refusal",
                        actual=status_field,
                        latency_ms=latency_ms
                    )
                # Unexpected numerical computation when refusal was expected
                return EvaluationResult(
                    case_id=case.id,
                    category="analytics",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.ABSTENTION_ERROR,
                    error_message="Expected calculation refusal / guard trigger, but computation succeeded.",
                    expected=case.expected_status,
                    actual=rec_dict.get("result_value"),
                    latency_ms=latency_ms
                )

        # 2. Normal Calculation Evaluation
        if raised_exception is not None:
            return EvaluationResult(
                case_id=case.id,
                category="analytics",
                query=case.query,
                status="FAIL",
                error_type=EvaluationErrorType.CALCULATION_ERROR,
                error_message=f"Calculation raised unexpected exception: {str(raised_exception)}",
                expected=case.expected_value,
                actual=f"exception_{type(raised_exception).__name__}",
                latency_ms=latency_ms
            )

        if actual_record is None and self.analytics_engine is not None:
            try:
                # If engine provided, run query
                res = self.analytics_engine.process_query(case.query)
                rec_dict = res.to_dict() if hasattr(res, "to_dict") else res
            except Exception as e:
                return EvaluationResult(
                    case_id=case.id,
                    category="analytics",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.CALCULATION_ERROR,
                    error_message=f"Analytics engine raised exception: {e}",
                    expected=case.expected_value,
                    actual="engine_exception",
                    latency_ms=latency_ms
                )
        elif actual_record is not None:
            rec_dict = actual_record.to_dict() if hasattr(actual_record, "to_dict") else actual_record
        else:
            return EvaluationResult(
                case_id=case.id,
                category="analytics",
                query=case.query,
                status="FAIL",
                error_type=EvaluationErrorType.SYSTEM_ERROR,
                error_message="No actual_record or analytics_engine provided.",
                latency_ms=latency_ms
            )

        # 3. Value Correctness Check
        val = rec_dict.get("result_value")
        if val is None and "calculation" in rec_dict and isinstance(rec_dict["calculation"], dict):
            val = rec_dict["calculation"].get("result_value")
        if val is None:
            val = rec_dict.get("value")

        if val is None:
            return EvaluationResult(
                case_id=case.id,
                category="analytics",
                query=case.query,
                status="FAIL",
                error_type=EvaluationErrorType.CALCULATION_ERROR,
                error_message="Calculation record did not produce a numerical result_value.",
                expected=case.expected_value,
                actual=None,
                latency_ms=latency_ms
            )

        try:
            actual_num = float(val)
        except (ValueError, TypeError):
            return EvaluationResult(
                case_id=case.id,
                category="analytics",
                query=case.query,
                status="FAIL",
                error_type=EvaluationErrorType.NUMERICAL_ERROR,
                error_message=f"Non-numerical calculation value returned: {val}",
                expected=case.expected_value,
                actual=val,
                latency_ms=latency_ms
            )

        if case.expected_value is not None:
            exp_num = float(case.expected_value)
            calc_type = rec_dict.get("calculation_type") or case.expected_calculation
            unit_val = rec_dict.get("result_unit") or case.expected_unit
            if case.tolerance is not None:
                is_match = abs(actual_num - exp_num) <= case.tolerance
                applied_tol = case.tolerance
            else:
                is_match, diff, applied_tol = DEFAULT_EVALUATION_TOLERANCES.is_value_within_tolerance(
                    actual_num,
                    exp_num,
                    metric_type=case.metric,
                    unit=unit_val,
                    calculation_type=calc_type
                )
            if not is_match:
                return EvaluationResult(
                    case_id=case.id,
                    category="analytics",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.NUMERICAL_ERROR,
                    error_message=f"Calculated value {actual_num} differs from expected {exp_num} beyond tolerance {applied_tol}.",
                    expected=exp_num,
                    actual=actual_num,
                    latency_ms=latency_ms
                )

        # 4. Unit Verification Check
        actual_unit = rec_dict.get("result_unit") or rec_dict.get("unit")
        if case.expected_unit and actual_unit:
            clean_exp_u = case.expected_unit.lower().strip()
            clean_act_u = str(actual_unit).lower().strip()
            if clean_exp_u not in clean_act_u and clean_act_u not in clean_exp_u:
                return EvaluationResult(
                    case_id=case.id,
                    category="analytics",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.UNIT_ERROR,
                    error_message=f"Unit mismatch: expected '{case.expected_unit}', got '{actual_unit}'.",
                    expected=case.expected_unit,
                    actual=actual_unit,
                    latency_ms=latency_ms
                )

        return EvaluationResult(
            case_id=case.id,
            category="analytics",
            query=case.query,
            status="PASS",
            expected={"value": case.expected_value, "unit": case.expected_unit},
            actual={"value": actual_num, "unit": actual_unit},
            latency_ms=latency_ms,
            details=rec_dict
        )

    def evaluate_batch(
        self,
        cases: List[BenchmarkCase],
        precomputed_records: Optional[Dict[str, Any]] = None,
        precomputed_exceptions: Optional[Dict[str, Exception]] = None
    ) -> EvaluatorCategorySummary:
        """
        Evaluates a batch of analytics benchmark cases.
        """
        results: List[EvaluationResult] = []
        calc_correct = 0
        refusal_expected = 0
        refusal_correct = 0
        unit_correct = 0

        for case in cases:
            rec = precomputed_records.get(case.id) if precomputed_records else None
            exc = precomputed_exceptions.get(case.id) if precomputed_exceptions else None

            res = self.evaluate_case(case, actual_record=rec, raised_exception=exc)
            results.append(res)

            is_refusal = case.expected_status in ["refusal", "abstain", "error", "insufficient_evidence"]
            if is_refusal:
                refusal_expected += 1
                if res.status == "PASS":
                    refusal_correct += 1
            else:
                if res.status == "PASS":
                    calc_correct += 1

            if res.error_type != EvaluationErrorType.UNIT_ERROR:
                unit_correct += 1

        total_cases = len(cases)
        passed_cases = sum(1 for r in results if r.status == "PASS")
        failed_cases = total_cases - passed_cases

        calc_acc = MetricSummary.compute("Calculation_Correctness", calc_correct, total_cases - refusal_expected or 1)
        refusal_acc = MetricSummary.compute("Refusal_Correctness", refusal_correct, refusal_expected or 1)
        unit_acc = MetricSummary.compute("Unit_Correctness", unit_correct, total_cases)

        err_dist: Dict[str, int] = {}
        for r in results:
            if r.error_type:
                err_dist[r.error_type.value] = err_dist.get(r.error_type.value, 0) + 1

        acc_pct = round((passed_cases / total_cases) * 100.0, 2) if total_cases > 0 else 0.0

        return EvaluatorCategorySummary(
            category="analytics",
            total_cases=total_cases,
            passed_cases=passed_cases,
            failed_cases=failed_cases,
            accuracy_pct=acc_pct,
            metrics={
                "Calculation_Correctness": calc_acc,
                "Refusal_Correctness": refusal_acc,
                "Unit_Correctness": unit_acc
            },
            error_distribution=err_dist,
            results=results
        )
