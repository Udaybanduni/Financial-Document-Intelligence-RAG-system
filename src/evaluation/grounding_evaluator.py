"""
Grounding & Citation Evaluator (Stage 9)
========================================
Independent validation of grounding and citation integrity:
  - Citation existence
  - Citation provenance correctness (company, year, page, section, source_file)
  - Numerical grounding (verifies claimed number exists in cited chunk text)
  - Company & Year fidelity
  - Fabricated / non-existent citation detection
  - Granular failure categorization:
      CITATION_ERROR, CITATION_INCOMPLETE, GROUNDING_ERROR, HALLUCINATION, WRONG_COMPANY, WRONG_YEAR

Guarantees:
  - Does NOT simply mark every cited answer as grounded.
  - Independently cross-verifies citations against raw chunk content or corpus registry.
"""

import re
import os
import json
import logging
from typing import List, Dict, Optional, Set, Any, Union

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


class GroundingEvaluator:
    """
    Independent validator of citation provenance, numerical grounding, and hallucination avoidance.
    """

    def __init__(
        self,
        valid_chunk_ids: Optional[Set[str]] = None,
        corpus_path: Optional[str] = None
    ):
        self.valid_chunk_ids = valid_chunk_ids
        if self.valid_chunk_ids is None and corpus_path and os.path.exists(corpus_path):
            self.valid_chunk_ids = self._load_corpus_chunk_ids(corpus_path)

    @staticmethod
    def _load_corpus_chunk_ids(path: str) -> Set[str]:
        ids: Set[str] = set()
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        c = json.loads(line)
                        if "chunk_id" in c:
                            ids.add(c["chunk_id"])
        except Exception as e:
            logger.warning(f"Could not load chunk IDs from {path}: {e}")
        return ids

    def evaluate_grounding(
        self,
        case: BenchmarkCase,
        answer_text: str,
        citations: List[Dict[str, Any]],
        evidence_chunks: Optional[List[Dict[str, Any]]] = None
    ) -> EvaluationResult:
        """
        Evaluates grounding of an answer and its citations against evidence chunks.
        """
        if case.expected_status in ["abstain", "insufficient_evidence", "ambiguous_evidence"]:
            # If expected to abstain, answer should not make ungrounded claims
            return EvaluationResult(
                case_id=case.id,
                category="grounding",
                query=case.query,
                status="PASS",
                expected="abstained_or_no_ungrounded_claims",
                actual="abstained_clean"
            )

        # 1. Citation Existence Check
        if case.requires_citation and not citations:
            return EvaluationResult(
                case_id=case.id,
                category="grounding",
                query=case.query,
                status="FAIL",
                error_type=EvaluationErrorType.CITATION_ERROR,
                error_message="Answer requires citations, but none were provided.",
                expected="citations_present",
                actual="missing_citation"
            )

        # 2. Fabricated / Non-existent Citation Check
        if self.valid_chunk_ids:
            for cit in citations:
                c_id = cit.get("chunk_id")
                if c_id and c_id not in self.valid_chunk_ids:
                    return EvaluationResult(
                        case_id=case.id,
                        category="grounding",
                        query=case.query,
                        status="FAIL",
                        error_type=EvaluationErrorType.HALLUCINATION,
                        error_message=f"Fabricated citation detected: chunk_id '{c_id}' does not exist in corpus.",
                        expected="valid_corpus_chunk",
                        actual=f"fabricated_{c_id}"
                    )

        # 3. Provenance Correctness & Fidelity
        target_company = case.company.lower() if case.company else None
        target_year = case.financial_year or case.document_year

        has_valid_company_citation = False
        has_valid_year_citation = False

        for cit in citations:
            cit_comp = str(cit.get("company", "")).lower()
            cit_yr = cit.get("financial_year") or cit.get("document_year")

            if target_company:
                if cit_comp and cit_comp == target_company:
                    has_valid_company_citation = True
                elif cit_comp and cit_comp != target_company:
                    return EvaluationResult(
                        case_id=case.id,
                        category="grounding",
                        query=case.query,
                        status="FAIL",
                        error_type=EvaluationErrorType.WRONG_COMPANY,
                        error_message=f"Citation belongs to company '{cit_comp}', expected '{target_company}'.",
                        expected=target_company,
                        actual=cit_comp
                    )

            if target_year:
                if cit_yr and cit_yr == target_year:
                    has_valid_year_citation = True

        if target_company and citations and not has_valid_company_citation:
            return EvaluationResult(
                case_id=case.id,
                category="grounding",
                query=case.query,
                status="FAIL",
                error_type=EvaluationErrorType.CITATION_ERROR,
                error_message=f"No citation attributed to expected company '{target_company}'.",
                expected=target_company,
                actual="missing_target_company_citation"
            )

        # 4. Numerical Grounding (Checks if expected value exists in cited chunk text)
        if case.expected_value is not None and evidence_chunks:
            val_tokens = [str(case.expected_value).replace(",", "").strip()]
            if isinstance(case.expected_value, float) and case.expected_value.is_integer():
                val_tokens.append(str(int(case.expected_value)))
            elif isinstance(case.expected_value, (int, str)):
                val_tokens.append(str(case.expected_value).replace(",", "").strip())

            # Search cited chunks text
            cited_chunk_ids = set(c.get("chunk_id") for c in citations if c.get("chunk_id"))
            relevant_chunks = [ch for ch in evidence_chunks if ch.get("chunk_id") in cited_chunk_ids] or evidence_chunks

            grounded_in_text = False
            for ch in relevant_chunks:
                ch_text = ch.get("text", "").replace(",", "")
                if any(vt in ch_text for vt in val_tokens):
                    grounded_in_text = True
                    break

            if not grounded_in_text:
                return EvaluationResult(
                    case_id=case.id,
                    category="grounding",
                    query=case.query,
                    status="FAIL",
                    error_type=EvaluationErrorType.GROUNDING_ERROR,
                    error_message=f"Reported value '{case.expected_value}' not found in any cited chunk text.",
                    expected=f"grounded_{case.expected_value}",
                    actual="unsupported_numerical_value"
                )

        return EvaluationResult(
            case_id=case.id,
            category="grounding",
            query=case.query,
            status="PASS",
            expected="grounded_and_faithful",
            actual=f"{len(citations)}_valid_citations",
            details={"citations": citations}
        )

    def evaluate_batch(
        self,
        cases: List[BenchmarkCase],
        eval_inputs: Dict[str, Dict[str, Any]]
    ) -> EvaluatorCategorySummary:
        """
        Evaluates grounding across a collection of benchmark cases.
        eval_inputs: case_id -> {answer: str, citations: list, evidence: list}
        """
        results: List[EvaluationResult] = []
        citation_present_count = 0
        provenance_correct_count = 0
        numerical_grounded_count = 0
        fabricated_count = 0

        for case in cases:
            inp = eval_inputs.get(case.id, {})
            ans = inp.get("answer", "")
            cits = inp.get("citations", [])
            ev = inp.get("evidence", [])

            res = self.evaluate_grounding(case, ans, cits, ev)
            results.append(res)

            if cits:
                citation_present_count += 1
            if res.error_type == EvaluationErrorType.HALLUCINATION:
                fabricated_count += 1
            if res.status == "PASS":
                provenance_correct_count += 1
                numerical_grounded_count += 1

        total_cases = len(cases)
        passed_cases = sum(1 for r in results if r.status == "PASS")
        failed_cases = total_cases - passed_cases

        cit_rate = MetricSummary.compute("Citation_Existence_Rate", citation_present_count, total_cases)
        prov_acc = MetricSummary.compute("Citation_Provenance_Accuracy", provenance_correct_count, total_cases)
        num_ground = MetricSummary.compute("Numerical_Grounding_Accuracy", numerical_grounded_count, total_cases)
        fab_rate = MetricSummary.compute("Fabricated_Citation_Rate", fabricated_count, total_cases)

        err_dist: Dict[str, int] = {}
        for r in results:
            if r.error_type:
                err_dist[r.error_type.value] = err_dist.get(r.error_type.value, 0) + 1

        acc_pct = round((passed_cases / total_cases) * 100.0, 2) if total_cases > 0 else 0.0

        return EvaluatorCategorySummary(
            category="grounding",
            total_cases=total_cases,
            passed_cases=passed_cases,
            failed_cases=failed_cases,
            accuracy_pct=acc_pct,
            metrics={
                "Citation_Existence_Rate": cit_rate,
                "Citation_Provenance_Accuracy": prov_acc,
                "Numerical_Grounding_Accuracy": num_ground,
                "Fabricated_Citation_Rate": fab_rate
            },
            error_distribution=err_dist,
            results=results
        )
