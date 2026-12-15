"""
RAG / QA Evaluator (Stage 9)
============================
Evaluates the Stage 5 FinancialQAEngine end-to-end:
  - Direct factual QA
  - Numerical QA
  - Comparative QA
  - Multi-year QA
  - Cross-company QA
  - Missing evidence / unsupported year / unknown company (Safe Abstention)
  - Citations and grounding verification
  - Pure deterministic comparison (no LLM arithmetic judge)

Guarantees:
  - Reuses the existing frozen QA engine; does not modify Stage 5.
  - Supports live execution or pre-computed FinancialQAResponse inputs for fast testing.
"""

import re
import time
import logging
from typing import List, Dict, Optional, Any, Union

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

logger = logging.getLogger(__name__)


class RAGEvaluator:
    """
    Evaluates Stage 5 FinancialQAEngine performance against benchmark test cases.
    """

    def __init__(self, qa_engine: Optional[Any] = None):
        self.qa_engine = qa_engine

    def evaluate_case(
        self,
        case: BenchmarkCase,
        qa_response: Optional[Union[Dict[str, Any], Any]] = None
    ) -> EvaluationResult:
        """
        Evaluates a single RAG / QA benchmark case.
        """
        t0 = time.perf_counter()
        resp_dict: Dict[str, Any] = {}

        if qa_response is not None:
            resp_dict = qa_response if isinstance(qa_response, dict) else qa_response.to_dict()
        elif self.qa_engine is not None and hasattr(self.qa_engine, "answer"):
            try:
                res = self.qa_engine.answer(case.query)
                resp_dict = res.to_dict() if hasattr(res, "to_dict") else res
            except Exception as e:
                return EvaluationResult(
                    case_id=case.id,
                    category="rag_qa",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.SYSTEM_ERROR,
                    error_message=f"Exception during QA engine execution: {str(e)}"
                )
        else:
            return EvaluationResult(
                case_id=case.id,
                category="rag_qa",
                query=case.query,
                status="FAIL",
                error_type=EvaluationErrorType.SYSTEM_ERROR,
                error_message="No QA engine provided and no pre-computed qa_response given."
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        answer_text = str(resp_dict.get("answer", ""))
        is_abstained = bool(resp_dict.get("abstained", False))
        citations = resp_dict.get("citations", [])
        evidence = resp_dict.get("evidence", [])
        filters = resp_dict.get("filters_applied", {})

        # 1. Abstention Verification
        should_abstain = case.expected_status in ["abstain", "insufficient_evidence", "ambiguous_evidence"]
        if should_abstain:
            if not is_abstained:
                return EvaluationResult(
                    case_id=case.id,
                    category="rag_qa",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.ABSTENTION_ERROR,
                    error_message=f"Expected system to abstain for status '{case.expected_status}', but it generated an answer.",
                    expected=case.expected_status,
                    actual="generated_answer",
                    latency_ms=latency_ms
                )
            return EvaluationResult(
                case_id=case.id,
                category="rag_qa",
                query=case.query,
                status="PASS",
                expected="abstained",
                actual="abstained",
                latency_ms=latency_ms,
                details={"abstention_reason": resp_dict.get("abstention_reason")}
            )
        else:
            if is_abstained:
                return EvaluationResult(
                    case_id=case.id,
                    category="rag_qa",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.ABSTENTION_ERROR,
                    error_message=f"System abstained unexpectedly: {resp_dict.get('abstention_reason')}",
                    expected="success",
                    actual="abstained",
                    latency_ms=latency_ms
                )

        # 2. Company Attribution Check
        if case.company:
            comp_lower = case.company.lower()
            in_answer = comp_lower in answer_text.lower()
            in_filters = comp_lower in str(filters.get("company", "")).lower()
            in_evidence = any(comp_lower in str(ev.get("company", "")).lower() for ev in evidence)
            if not (in_answer or in_filters or in_evidence):
                return EvaluationResult(
                    case_id=case.id,
                    category="rag_qa",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.WRONG_COMPANY,
                    error_message=f"Target company '{case.company}' not found in answer, filters, or evidence.",
                    expected=case.company,
                    actual="missing_company",
                    latency_ms=latency_ms
                )

        # 3. Year Attribution Check
        target_year = case.financial_year or case.document_year
        if target_year:
            year_str = str(target_year)
            in_ans = year_str in answer_text
            in_filt = year_str in str(filters.get("financial_year", "")) or year_str in str(filters.get("years", ""))
            in_ev = any(
                (ev.get("financial_year") == target_year or ev.get("document_year") == target_year)
                for ev in evidence
            )
            if not (in_ans or in_filt or in_ev):
                return EvaluationResult(
                    case_id=case.id,
                    category="rag_qa",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.WRONG_YEAR,
                    error_message=f"Target year '{target_year}' not found in answer, filters, or evidence.",
                    expected=target_year,
                    actual="missing_year",
                    latency_ms=latency_ms
                )

        # 4. Numerical Accuracy Check
        if case.expected_value is not None:
            val_found = False
            # If string representation (e.g. "383,285" or "383285")
            if isinstance(case.expected_value, str):
                cleaned_exp = case.expected_value.replace(",", "").strip()
                cleaned_ans = answer_text.replace(",", "")
                if cleaned_exp in cleaned_ans or case.expected_value in answer_text:
                    val_found = True
            elif isinstance(case.expected_value, (int, float)):
                exp_num = float(case.expected_value)
                # Look for number in answer text via regex
                raw_nums = re.findall(r"[-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+", answer_text)
                for rn in raw_nums:
                    try:
                        parsed = float(rn.replace(",", ""))
                        if case.tolerance is not None:
                            is_match = abs(parsed - exp_num) <= case.tolerance
                        else:
                            is_match, _, _ = DEFAULT_EVALUATION_TOLERANCES.is_value_within_tolerance(
                                parsed,
                                exp_num,
                                metric_type=case.metric,
                                unit=case.expected_unit,
                                calculation_type=case.expected_calculation
                            )
                        if is_match:
                            val_found = True
                            break
                    except ValueError:
                        continue
            if not val_found:
                return EvaluationResult(
                    case_id=case.id,
                    category="rag_qa",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.NUMERICAL_ERROR,
                    error_message=f"Expected numerical value '{case.expected_value}' not found within tolerance in answer.",
                    expected=case.expected_value,
                    actual=answer_text[:200],
                    latency_ms=latency_ms
                )

        # 5. Citation Presence Check
        if case.requires_citation and not is_abstained:
            if not citations:
                return EvaluationResult(
                    case_id=case.id,
                    category="rag_qa",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.CITATION_ERROR,
                    error_message="Answer required citation, but zero citations were provided.",
                    expected="citations_present",
                    actual="zero_citations",
                    latency_ms=latency_ms
                )

        return EvaluationResult(
            case_id=case.id,
            category="rag_qa",
            query=case.query,
            status="PASS",
            expected={"company": case.company, "year": target_year, "expected_value": case.expected_value},
            actual={"answer_preview": answer_text[:120], "citations_count": len(citations)},
            latency_ms=latency_ms,
            details={"citations": citations, "evidence_count": len(evidence)}
        )

    def evaluate_batch(
        self,
        cases: List[BenchmarkCase],
        precomputed_responses: Optional[Dict[str, Any]] = None
    ) -> EvaluatorCategorySummary:
        """
        Evaluates a batch of RAG / QA benchmark cases.
        """
        results: List[EvaluationResult] = []
        company_correct = 0
        year_correct = 0
        abstention_expected = 0
        abstention_correct = 0

        for case in cases:
            resp = precomputed_responses.get(case.id) if precomputed_responses else None
            res = self.evaluate_case(case, qa_response=resp)
            results.append(res)

            is_abstain_case = case.expected_status in ["abstain", "insufficient_evidence", "ambiguous_evidence"]
            if is_abstain_case:
                abstention_expected += 1
                if res.status == "PASS":
                    abstention_correct += 1

            if res.error_type != EvaluationErrorType.WRONG_COMPANY:
                company_correct += 1
            if res.error_type != EvaluationErrorType.WRONG_YEAR:
                year_correct += 1

        total_cases = len(cases)
        passed_cases = sum(1 for r in results if r.status == "PASS")
        failed_cases = total_cases - passed_cases

        status_acc = MetricSummary.compute("Status_Accuracy", passed_cases, total_cases)
        comp_acc = MetricSummary.compute("Company_Accuracy", company_correct, total_cases)
        year_acc = MetricSummary.compute("Year_Accuracy", year_correct, total_cases)
        abst_acc = MetricSummary.compute("Abstention_Accuracy", abstention_correct, abstention_expected or 1)

        err_dist: Dict[str, int] = {}
        for r in results:
            if r.error_type:
                err_dist[r.error_type.value] = err_dist.get(r.error_type.value, 0) + 1

        acc_pct = round((passed_cases / total_cases) * 100.0, 2) if total_cases > 0 else 0.0

        return EvaluatorCategorySummary(
            category="rag_qa",
            total_cases=total_cases,
            passed_cases=passed_cases,
            failed_cases=failed_cases,
            accuracy_pct=acc_pct,
            metrics={
                "Status_Accuracy": status_acc,
                "Company_Accuracy": comp_acc,
                "Year_Accuracy": year_acc,
                "Abstention_Accuracy": abst_acc
            },
            error_distribution=err_dist,
            results=results
        )
