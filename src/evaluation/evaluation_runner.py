"""
Evaluation Runner & Orchestrator (Stage 9)
==========================================
End-to-end execution runner across all benchmark categories:
  - Dispatches test cases to category evaluators:
      * RetrievalEvaluator
      * RAGEvaluator
      * GroundingEvaluator
      * AnalyticsEvaluator
      * IntelligenceEvaluator
      * RiskEvaluator
  - Instruments execution with QueryTracer & MetricsLogger for latency observability
  - Captures full diagnostic error analysis via ErrorAnalyzer
  - Produces structured evaluation summaries for ReportGenerator
"""

import time
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any, Union

try:
    from evaluation.evaluation_types import (
        BenchmarkCase,
        EvaluationResult,
        EvaluatorCategorySummary,
        MetricSummary
    )
    from evaluation.benchmark_loader import BenchmarkLoader
    from evaluation.metrics import EvaluationMetrics
    from evaluation.retrieval_evaluator import RetrievalEvaluator
    from evaluation.rag_evaluator import RAGEvaluator
    from evaluation.grounding_evaluator import GroundingEvaluator
    from evaluation.analytics_evaluator import AnalyticsEvaluator
    from evaluation.intelligence_evaluator import IntelligenceEvaluator
    from evaluation.risk_evaluator import RiskEvaluator
    from evaluation.error_analyzer import ErrorAnalyzer
    from observability.query_tracer import QueryTracer
    from observability.metrics_logger import MetricsLogger
    from observability.audit_logger import AuditLogger
except ImportError:
    from src.evaluation.evaluation_types import (
        BenchmarkCase,
        EvaluationResult,
        EvaluatorCategorySummary,
        MetricSummary
    )
    from src.evaluation.benchmark_loader import BenchmarkLoader
    from src.evaluation.metrics import EvaluationMetrics
    from src.evaluation.retrieval_evaluator import RetrievalEvaluator
    from src.evaluation.rag_evaluator import RAGEvaluator
    from src.evaluation.grounding_evaluator import GroundingEvaluator
    from src.evaluation.analytics_evaluator import AnalyticsEvaluator
    from src.evaluation.intelligence_evaluator import IntelligenceEvaluator
    from src.evaluation.risk_evaluator import RiskEvaluator
    from src.evaluation.error_analyzer import ErrorAnalyzer
    from src.observability.query_tracer import QueryTracer
    from src.observability.metrics_logger import MetricsLogger
    from src.observability.audit_logger import AuditLogger

logger = logging.getLogger(__name__)


@dataclass
class EvaluationRunSummary:
    """Consolidated summary of a complete benchmark evaluation run."""
    run_id: str
    timestamp: float
    total_cases: int
    total_passed: int
    total_failed: int
    overall_accuracy_pct: float
    category_summaries: Dict[str, EvaluatorCategorySummary]
    latency_distributions: Dict[str, Dict[str, float]]
    error_analysis: Dict[str, Any]
    all_results: List[EvaluationResult] = field(default_factory=list)
    benchmark_behavioral_pass_rate_pct: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "total_cases": self.total_cases,
            "total_passed": self.total_passed,
            "total_failed": self.total_failed,
            "overall_accuracy_pct": self.overall_accuracy_pct,
            "benchmark_behavioral_pass_rate_pct": self.benchmark_behavioral_pass_rate_pct or self.overall_accuracy_pct,
            "category_summaries": {k: v.to_dict() for k, v in self.category_summaries.items()},
            "latency_distributions": self.latency_distributions,
            "error_analysis": self.error_analysis,
            "all_results": [r.to_dict() for r in self.all_results]
        }


class EvaluationRunner:
    """
    Orchestrates the execution of the evaluation suite across all 6 categories.
    """

    def __init__(
        self,
        retriever: Optional[Any] = None,
        qa_engine: Optional[Any] = None,
        analytics_engine: Optional[Any] = None,
        intelligence_engine: Optional[Any] = None,
        risk_engine: Optional[Any] = None,
        audit_logger: Optional[AuditLogger] = None
    ):
        self.retrieval_eval = RetrievalEvaluator(retriever)
        self.rag_eval = RAGEvaluator(qa_engine)
        self.grounding_eval = GroundingEvaluator()
        self.analytics_eval = AnalyticsEvaluator(analytics_engine)
        self.intelligence_eval = IntelligenceEvaluator(intelligence_engine)
        self.risk_eval = RiskEvaluator(risk_engine)
        self.metrics_logger = MetricsLogger()
        self.audit_logger = audit_logger or AuditLogger()

    def run_benchmark(
        self,
        cases: List[BenchmarkCase],
        precomputed_data: Optional[Dict[str, Any]] = None
    ) -> EvaluationRunSummary:
        """
        Runs the full evaluation benchmark over the provided cases.
        precomputed_data: optional mapping of case_id -> precomputed response/record for fast execution.
        """
        run_id = f"eval_run_{int(time.time())}"
        start_time = time.time()
        category_cases: Dict[str, List[BenchmarkCase]] = {}
        for c in cases:
            category_cases.setdefault(c.category, []).append(c)

        category_summaries: Dict[str, EvaluatorCategorySummary] = {}
        all_results: List[EvaluationResult] = []

        # 1. Retrieval
        if "retrieval" in category_cases:
            ret_cases = category_cases["retrieval"]
            ret_inputs = {c.id: precomputed_data.get(c.id) for c in ret_cases if precomputed_data and c.id in precomputed_data}
            cat_sum = self.retrieval_eval.evaluate_batch(ret_cases, precomputed_items=ret_inputs or None)
            category_summaries["retrieval"] = cat_sum
            all_results.extend(cat_sum.results)

        # 2. RAG QA
        if "rag_qa" in category_cases:
            qa_cases = category_cases["rag_qa"]
            qa_inputs = {c.id: precomputed_data.get(c.id) for c in qa_cases if precomputed_data and c.id in precomputed_data}
            cat_sum = self.rag_eval.evaluate_batch(qa_cases, precomputed_responses=qa_inputs or None)
            category_summaries["rag_qa"] = cat_sum
            all_results.extend(cat_sum.results)

        # 3. Grounding
        if "grounding" in category_cases:
            gr_cases = category_cases["grounding"]
            gr_inputs = {c.id: precomputed_data.get(c.id, {}) for c in gr_cases if precomputed_data and c.id in precomputed_data}
            cat_sum = self.grounding_eval.evaluate_batch(gr_cases, eval_inputs=gr_inputs)
            category_summaries["grounding"] = cat_sum
            all_results.extend(cat_sum.results)

        # 4. Analytics
        if "analytics" in category_cases:
            an_cases = category_cases["analytics"]
            an_inputs = {c.id: precomputed_data.get(c.id) for c in an_cases if precomputed_data and c.id in precomputed_data}
            cat_sum = self.analytics_eval.evaluate_batch(an_cases, precomputed_records=an_inputs or None)
            category_summaries["analytics"] = cat_sum
            all_results.extend(cat_sum.results)

        # 5. Intelligence (Stage 7)
        if "intelligence" in category_cases:
            it_cases = category_cases["intelligence"]
            it_inputs = {c.id: precomputed_data.get(c.id) for c in it_cases if precomputed_data and c.id in precomputed_data}
            cat_sum = self.intelligence_eval.evaluate_batch(it_cases, precomputed_results=it_inputs or None)
            category_summaries["intelligence"] = cat_sum
            all_results.extend(cat_sum.results)

        # 6. Risk (Stage 8)
        if "risk" in category_cases:
            rk_cases = category_cases["risk"]
            rk_inputs = {c.id: precomputed_data.get(c.id) for c in rk_cases if precomputed_data and c.id in precomputed_data}
            cat_sum = self.risk_eval.evaluate_batch(rk_cases, precomputed_results=rk_inputs or None)
            category_summaries["risk"] = cat_sum
            all_results.extend(cat_sum.results)

        # Error analysis
        error_analysis = ErrorAnalyzer.aggregate_errors(all_results)

        # Latency statistics across all results with latency_ms recorded
        latencies = [r.latency_ms for r in all_results if r.latency_ms is not None]
        overall_latency = EvaluationMetrics.calculate_latency_stats(latencies)
        latency_distributions = {"overall": overall_latency}

        total_cases = len(cases)
        total_passed = sum(1 for r in all_results if r.status == "PASS")
        total_failed = total_cases - total_passed
        overall_acc = round((total_passed / total_cases) * 100.0, 2) if total_cases > 0 else 0.0

        summary = EvaluationRunSummary(
            run_id=run_id,
            timestamp=start_time,
            total_cases=total_cases,
            total_passed=total_passed,
            total_failed=total_failed,
            overall_accuracy_pct=overall_acc,
            benchmark_behavioral_pass_rate_pct=overall_acc,
            category_summaries=category_summaries,
            latency_distributions=latency_distributions,
            error_analysis=error_analysis,
            all_results=all_results
        )

        # Log event to audit logger
        self.audit_logger.log_event("evaluation_run_completed", {
            "run_id": run_id,
            "total_cases": total_cases,
            "accuracy_pct": overall_acc,
            "passed": total_passed,
            "failed": total_failed
        })

        return summary
