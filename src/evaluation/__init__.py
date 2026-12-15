"""
Stage 9: Evaluation Package
===========================
Exports core schemas, evaluators, runners, and report generators for Stage 9.
"""

try:
    from evaluation.evaluation_types import (
        BenchmarkCase,
        EvaluationErrorType,
        EvaluationResult,
        MetricSummary,
        EvaluatorCategorySummary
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
    from evaluation.evaluation_runner import EvaluationRunner, EvaluationRunSummary
    from evaluation.report_generator import ReportGenerator
except ImportError:
    from src.evaluation.evaluation_types import (
        BenchmarkCase,
        EvaluationErrorType,
        EvaluationResult,
        MetricSummary,
        EvaluatorCategorySummary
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
    from src.evaluation.evaluation_runner import EvaluationRunner, EvaluationRunSummary
    from src.evaluation.report_generator import ReportGenerator

__all__ = [
    "BenchmarkCase",
    "EvaluationErrorType",
    "EvaluationResult",
    "MetricSummary",
    "EvaluatorCategorySummary",
    "BenchmarkLoader",
    "EvaluationMetrics",
    "RetrievalEvaluator",
    "RAGEvaluator",
    "GroundingEvaluator",
    "AnalyticsEvaluator",
    "IntelligenceEvaluator",
    "RiskEvaluator",
    "ErrorAnalyzer",
    "EvaluationRunner",
    "EvaluationRunSummary",
    "ReportGenerator",
]
