"""
Evaluation Types & Data Schemas (Stage 9)
=========================================
Standardized schemas for the independent evaluation and observability layer:
  - BenchmarkCase: Schema for evaluation benchmark entries.
  - EvaluationErrorType: Standardized error taxonomy.
  - EvaluationResult: Individual test case result with diagnostic explanations.
  - MetricSummary: Numerator, denominator, percentage, and descriptive metadata.
  - AggregateEvaluationReport: Full consolidated report container.
"""

from enum import Enum
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any, Union, Tuple


class EvaluationErrorType(str, Enum):
    """Standardized Stage 9 error taxonomy."""
    RETRIEVAL_ERROR = "RETRIEVAL_ERROR"
    WRONG_COMPANY = "WRONG_COMPANY"
    WRONG_YEAR = "WRONG_YEAR"
    WRONG_SECTION = "WRONG_SECTION"
    MISSING_EVIDENCE = "MISSING_EVIDENCE"
    AMBIGUOUS_EVIDENCE = "AMBIGUOUS_EVIDENCE"
    CITATION_ERROR = "CITATION_ERROR"
    CITATION_INCOMPLETE = "CITATION_INCOMPLETE"
    NUMERICAL_ERROR = "NUMERICAL_ERROR"
    CALCULATION_ERROR = "CALCULATION_ERROR"
    GROUNDING_ERROR = "GROUNDING_ERROR"
    ABSTENTION_ERROR = "ABSTENTION_ERROR"
    HALLUCINATION = "HALLUCINATION"
    INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"
    UNIT_ERROR = "UNIT_ERROR"
    SYSTEM_ERROR = "SYSTEM_ERROR"
    TIMEOUT = "TIMEOUT"


@dataclass(frozen=True)
class CentralizedEvaluationTolerances:
    """
    Centralized, metric-aware deterministic numerical evaluation tolerances.
    Replaces loose percentage tolerances with rigorous financial verification standards.

    Tolerances:
      1. raw_financial_value_abs_tol: 1e-4
         Applicable: Raw normalized financial figures (e.g. Net sales $383,285M).
         Rationale: Normalized financial values are exact deterministic extractions;
                    no percentage deviation is permissible. Allows only minor float representation noise.

      2. percentage_abs_tol: 0.05 (5 basis points / 0.05 pp)
         Applicable: Margins (Gross, Operating, Net) and percentage rates (e.g. 30.29%).
         Rationale: Accommodates legitimate floating-point rounding differences (e.g. 30.291% vs 30.29%)
                    while strictly failing materially different figures.

      3. derived_calculation_abs_tol: 0.05
         Applicable: Derived calculations (YoY growth %, CAGR %, absolute changes).
         Rationale: Fixed numerical floating-point epsilon; never computed as a percentage of the financial base.

      4. unit_conversion_abs_tol: 1e-3
         Applicable: Post-normalization currency scale conversions ($B to $M).
         Rationale: Deterministic factor multiplication (x1000) must preserve exactitude.
    """
    raw_financial_value_abs_tol: float = 1e-4
    percentage_abs_tol: float = 0.05
    derived_calculation_abs_tol: float = 0.05
    unit_conversion_abs_tol: float = 1e-3

    def is_value_within_tolerance(
        self,
        actual: float,
        expected: float,
        metric_type: Optional[str] = None,
        unit: Optional[str] = None,
        calculation_type: Optional[str] = None
    ) -> Tuple[bool, float, float]:
        """
        Determines whether actual value matches expected value within the metric-specific tolerance.
        Returns (is_match, diff, applied_tolerance).
        """
        diff = abs(actual - expected)
        u_clean = str(unit).lower().strip() if unit else ""
        m_clean = str(metric_type).lower().strip() if metric_type else ""
        c_clean = str(calculation_type).lower().strip() if calculation_type else ""
        combined = f"{m_clean} {c_clean}"

        if u_clean in ["%", "bps", "percent", "percentage"] or "margin" in combined:
            tol = self.percentage_abs_tol
        elif any(k in combined for k in ["yoy", "cagr", "growth"]):
            tol = self.derived_calculation_abs_tol
        elif any(k in combined for k in ["conversion", "scale"]):
            tol = self.unit_conversion_abs_tol
        elif any(k in combined for k in ["change", "diff", "delta"]):
            tol = self.derived_calculation_abs_tol
        else:
            # Raw financial value or currency amount
            tol = self.raw_financial_value_abs_tol

        return diff <= tol, diff, tol


DEFAULT_EVALUATION_TOLERANCES = CentralizedEvaluationTolerances()


@dataclass
class BenchmarkCase:
    """
    Structured representation of a single benchmark test case across Stages 1-8.
    """
    id: str
    category: str  # 'retrieval', 'rag_qa', 'grounding', 'analytics', 'intelligence', 'risk'
    query: str
    expected_status: str = "success"  # 'success', 'insufficient_evidence', 'ambiguous_evidence', 'abstain'
    expected_intent: Optional[str] = None
    company: Optional[str] = None
    companies: Optional[List[str]] = None
    financial_year: Optional[int] = None
    financial_years: Optional[List[int]] = None
    document_year: Optional[int] = None
    metric: Optional[str] = None
    expected_value: Optional[Union[float, str, List[Any]]] = None
    expected_unit: Optional[str] = None
    expected_calculation: Optional[str] = None
    expected_chunk_ids: Optional[List[str]] = None
    expected_pages: Optional[List[int]] = None
    expected_section: Optional[str] = None
    expected_signals: Optional[List[str]] = None
    expected_patterns: Optional[List[str]] = None
    expected_tier: Optional[str] = None
    requires_citation: bool = True
    ground_truth_text: Optional[str] = None
    tolerance: Optional[float] = None  # None -> uses CentralizedEvaluationTolerances
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkCase":
        # Copy and clean kwargs
        kwargs = dict(data)
        # Ensure list conversions if needed
        if "companies" in kwargs and isinstance(kwargs["companies"], list):
            kwargs["companies"] = list(kwargs["companies"])
        if "financial_years" in kwargs and isinstance(kwargs["financial_years"], list):
            kwargs["financial_years"] = [int(y) for y in kwargs["financial_years"]]
        return cls(**kwargs)


@dataclass
class MetricSummary:
    """
    Standardized numerical metric container reporting raw counts and percentages.
    Rule: Never report only percentages without raw counts.
    """
    metric_name: str
    numerator: int
    denominator: int
    percentage: float
    notes: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def compute(cls, name: str, num: int, den: int, notes: Optional[str] = None) -> "MetricSummary":
        pct = round((num / den) * 100.0, 2) if den > 0 else 0.0
        return cls(metric_name=name, numerator=num, denominator=den, percentage=pct, notes=notes)


@dataclass
class EvaluationResult:
    """
    Outcome of evaluating a single BenchmarkCase.
    Captures exact pass/fail state, standardized error taxonomy, and detailed diagnosis.
    """
    case_id: str
    category: str
    query: str
    status: str  # 'PASS' or 'FAIL'
    error_type: Optional[EvaluationErrorType] = None
    error_message: Optional[str] = None
    expected: Optional[Any] = None
    actual: Optional[Any] = None
    latency_ms: Optional[float] = None
    trace_id: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.error_type:
            d["error_type"] = self.error_type.value
        return d


@dataclass
class EvaluatorCategorySummary:
    """Consolidated metrics and results for a single evaluation category."""
    category: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    accuracy_pct: float
    metrics: Dict[str, MetricSummary]
    error_distribution: Dict[str, int] = field(default_factory=dict)
    results: List[EvaluationResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "failed_cases": self.failed_cases,
            "accuracy_pct": self.accuracy_pct,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "error_distribution": self.error_distribution,
            "results": [r.to_dict() for r in self.results]
        }
