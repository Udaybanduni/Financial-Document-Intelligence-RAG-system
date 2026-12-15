"""
Retrieval Evaluator (Stage 9)
=============================
Evaluates the existing Stage 4 retrieval and Stage 5 retriever pipelines:
  - Hit@1, Hit@3, Hit@5
  - Mean Reciprocal Rank (MRR)
  - Wrong-company retrieval rate
  - Wrong-year retrieval rate
  - Precision & relevance checks
  - Standardized error classification (RETRIEVAL_ERROR, WRONG_COMPANY, WRONG_YEAR)

Guarantees:
  - Reuses the existing frozen retrieval system; does NOT rebuild or duplicate retrieval logic.
  - Supports both live FinancialRAGRetriever / HybridRetriever and pre-computed test responses.
"""

import time
import logging
from typing import List, Dict, Optional, Any, Tuple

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


class RetrievalEvaluator:
    """
    Evaluates Stage 4 & Stage 5 retrieval performance against gold benchmark expectations.
    """

    def __init__(self, retriever: Optional[Any] = None):
        """
        retriever: FinancialRAGRetriever, HybridRetriever, or compatible retrieval interface.
        """
        self.retriever = retriever

    def evaluate_case(
        self,
        case: BenchmarkCase,
        retrieved_items: Optional[List[Dict[str, Any]]] = None
    ) -> EvaluationResult:
        """
        Evaluates a single retrieval benchmark case.
        If retrieved_items is None, invokes self.retriever.retrieve(case.query).
        """
        t0 = time.perf_counter()
        raw_items: List[Dict[str, Any]] = []

        if retrieved_items is not None:
            raw_items = retrieved_items
        elif self.retriever is not None:
            try:
                # Support both FinancialRAGRetriever (returns EvidencePack) and HybridRetriever (returns list of dicts/tuples)
                if hasattr(self.retriever, "retrieve"):
                    res = self.retriever.retrieve(case.query)
                    if hasattr(res, "evidence"):  # EvidencePack
                        raw_items = [item.to_dict() for item in res.evidence]
                    elif isinstance(res, list):
                        raw_items = [it if isinstance(it, dict) else it.to_dict() for it in res]
                else:
                    return EvaluationResult(
                        case_id=case.id,
                        category="retrieval",
                        query=case.query,
                        status="FAIL",
                        error_type=EvaluationErrorType.SYSTEM_ERROR,
                        error_message="Retriever does not provide a retrieve() method."
                    )
            except Exception as e:
                return EvaluationResult(
                    case_id=case.id,
                    category="retrieval",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.SYSTEM_ERROR,
                    error_message=f"Exception during retrieval: {str(e)}"
                )
        else:
            return EvaluationResult(
                case_id=case.id,
                category="retrieval",
                query=case.query,
                status="FAIL",
                error_type=EvaluationErrorType.SYSTEM_ERROR,
                error_message="No retriever provided and no pre-computed retrieved_items given."
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Evaluate relevance
        # 1. Match against expected chunk IDs if specified
        first_hit_rank: Optional[int] = None
        has_wrong_company = False
        has_wrong_year = False
        target_company = case.company.lower() if case.company else None
        target_year = case.financial_year or case.document_year

        for rank_idx, item in enumerate(raw_items, start=1):
            c_id = str(item.get("chunk_id", ""))
            i_comp = str(item.get("company", "")).lower()
            i_fin_year = item.get("financial_year")
            i_doc_year = item.get("document_year")

            # Check company alignment
            if target_company and i_comp and i_comp != target_company:
                has_wrong_company = True

            # Check year alignment if specified
            if target_year and (i_fin_year or i_doc_year):
                item_year = i_fin_year or i_doc_year
                if item_year != target_year:
                    has_wrong_year = True

            # Determine hit
            is_hit = False
            if case.expected_chunk_ids and c_id in case.expected_chunk_ids:
                is_hit = True
            elif case.expected_pages and any(p in case.expected_pages for p in item.get("pages", [])):
                if not target_company or i_comp == target_company:
                    is_hit = True
            elif case.ground_truth_text and case.ground_truth_text.lower() in item.get("text", "").lower():
                is_hit = True
            elif not case.expected_chunk_ids and not case.expected_pages and not case.ground_truth_text:
                # If only metadata is given, matching company and year is considered a hit
                if target_company and i_comp == target_company:
                    if not target_year or (i_fin_year == target_year or i_doc_year == target_year):
                        is_hit = True

            if is_hit and first_hit_rank is None:
                first_hit_rank = rank_idx

        # Pass / Fail evaluation
        error_type: Optional[EvaluationErrorType] = None
        error_msg: Optional[str] = None

        if case.expected_status in ["abstain", "insufficient_evidence"]:
            # For negative / out-of-scope retrieval cases, success means no relevant chunks were falsely matched
            is_pass = (first_hit_rank is None)
            if not is_pass:
                error_type = EvaluationErrorType.RETRIEVAL_ERROR
                error_msg = f"Expected zero hits for abstain query, but matched chunk at rank {first_hit_rank}."
        else:
            is_pass = (first_hit_rank is not None and first_hit_rank <= 5)
            if not is_pass:
                if has_wrong_company and not any(str(it.get("company", "")).lower() == target_company for it in raw_items):
                    error_type = EvaluationErrorType.WRONG_COMPANY
                    error_msg = f"Retrieved items belong to wrong company, expected '{case.company}'."
                elif has_wrong_year and not any((it.get("financial_year") == target_year or it.get("document_year") == target_year) for it in raw_items):
                    error_type = EvaluationErrorType.WRONG_YEAR
                    error_msg = f"Retrieved items belong to wrong year, expected '{target_year}'."
                else:
                    error_type = EvaluationErrorType.RETRIEVAL_ERROR
                    error_msg = f"Expected chunk/content not found in top-{len(raw_items)} retrieval results."

        return EvaluationResult(
            case_id=case.id,
            category="retrieval",
            query=case.query,
            status="PASS" if is_pass else "FAIL",
            error_type=error_type,
            error_message=error_msg,
            expected={"chunk_ids": case.expected_chunk_ids, "company": case.company, "year": target_year},
            actual={"retrieved_count": len(raw_items), "first_hit_rank": first_hit_rank},
            latency_ms=latency_ms,
            details={
                "first_hit_rank": first_hit_rank,
                "has_wrong_company": has_wrong_company,
                "has_wrong_year": has_wrong_year,
                "top_chunks": [it.get("chunk_id") for it in raw_items[:5]]
            }
        )

    def evaluate_batch(
        self,
        cases: List[BenchmarkCase],
        precomputed_items: Optional[Dict[str, List[Dict[str, Any]]]] = None
    ) -> EvaluatorCategorySummary:
        """
        Evaluates a batch of retrieval benchmark cases, strictly separating positive retrieval
        queries (for Hit@1, Hit@3, Hit@5, and MRR denominators) and negative/out-of-scope queries
        (for rejection accuracy).
        """
        results: List[EvaluationResult] = []
        pos_ranks: List[Optional[int]] = []
        pos_cases: List[BenchmarkCase] = []
        neg_cases: List[BenchmarkCase] = []
        neg_correct_rejections = 0
        wrong_company_count = 0
        wrong_year_count = 0

        for case in cases:
            items = precomputed_items.get(case.id) if precomputed_items else None
            res = self.evaluate_case(case, retrieved_items=items)
            results.append(res)

            is_negative = case.expected_status in ["abstain", "insufficient_evidence", "out_of_scope"]
            if is_negative:
                neg_cases.append(case)
                if res.status == "PASS":
                    neg_correct_rejections += 1
            else:
                pos_cases.append(case)
                rank = res.details.get("first_hit_rank")
                pos_ranks.append(rank)

            if res.details.get("has_wrong_company"):
                wrong_company_count += 1
            if res.details.get("has_wrong_year"):
                wrong_year_count += 1

        total_cases = len(cases)
        passed_cases = sum(1 for r in results if r.status == "PASS")
        failed_cases = total_cases - passed_cases

        # Positive retrieval metrics strictly computed over positive cases
        num_pos = len(pos_cases)
        hit1 = EvaluationMetrics.calculate_hit_at_k(pos_ranks, 1)
        hit3 = EvaluationMetrics.calculate_hit_at_k(pos_ranks, 3)
        hit5 = EvaluationMetrics.calculate_hit_at_k(pos_ranks, 5)
        mrr = EvaluationMetrics.calculate_mrr(pos_ranks)

        # Negative retrieval metrics strictly computed over negative cases
        num_neg = len(neg_cases)
        rejection_acc = MetricSummary.compute("Negative_Rejection_Accuracy", neg_correct_rejections, num_neg)

        wrong_comp_m = MetricSummary.compute("Wrong_Company_Rate", wrong_company_count, total_cases)
        wrong_year_m = MetricSummary.compute("Wrong_Year_Rate", wrong_year_count, total_cases)

        err_dist: Dict[str, int] = {}
        for r in results:
            if r.error_type:
                err_dist[r.error_type.value] = err_dist.get(r.error_type.value, 0) + 1

        acc_pct = round((passed_cases / total_cases) * 100.0, 2) if total_cases > 0 else 0.0

        metrics = {
            "Hit@1": hit1,
            "Hit@3": hit3,
            "Hit@5": hit5,
            "MRR": mrr,
            "Negative_Rejection_Accuracy": rejection_acc,
            "Wrong_Company_Rate": wrong_comp_m,
            "Wrong_Year_Rate": wrong_year_m
        }

        return EvaluatorCategorySummary(
            category="retrieval",
            total_cases=total_cases,
            passed_cases=passed_cases,
            failed_cases=failed_cases,
            accuracy_pct=acc_pct,
            metrics=metrics,
            error_distribution=err_dist,
            results=results
        )
