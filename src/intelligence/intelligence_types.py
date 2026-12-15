"""
Financial Intelligence Types & Centralized Thresholds (Stage 7)
==============================================================
Defines the core data structures, enums, centralized thresholds,
and response schemas for the Stage 7 Financial Intelligence layer.

Guarantees:
  - Centralized analytical thresholds: No scattered hardcoded numbers.
  - Neutral, factual pattern framing: No subjective 'is_favorable' labels.
  - Guarded Operating Leverage structure: Prevents invalid/infinite DOL emissions.
  - Complete provenance and audit metadata.
"""

from enum import Enum
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any, Tuple, Union

try:
    from analytics.metric_types import FinancialMetricType
    from analytics.calculator import CalculationRecord
    from analytics.extractor import ExtractedFinancialValue, MissingEvidenceState, AmbiguousExtractionState
except ImportError:
    from src.analytics.metric_types import FinancialMetricType
    from src.analytics.calculator import CalculationRecord
    from src.analytics.extractor import ExtractedFinancialValue, MissingEvidenceState, AmbiguousExtractionState


@dataclass(frozen=True)
class IntelligenceThresholds:
    """Centralized analytical thresholds and constants for Stage 7 intelligence."""
    # Trend classification thresholds (percentage points)
    trend_epsilon: float = 1.0                    # Minimum YoY % to consider growth/decline vs flat
    acceleration_epsilon: float = 1.0             # Minimum delta YoY % to declare acceleration
    turnaround_growth_threshold: float = 5.0      # Minimum % jump for turnaround classification (canonical)
    
    # Margin thresholds
    stable_margin_bps: float = 25.0               # Basis points (0.25 pp); movements within this are stable
    
    # R&D intensity thresholds
    rd_intensity_drift_threshold: float = 0.50    # Minimum pp of revenue change to declare intensity shift
    
    # Degree of Operating Leverage (DOL) guards
    zero_revenue_epsilon: float = 1e-6            # Revenue below this treated as zero
    dol_zero_growth_epsilon: float = 0.1          # Revenue growth below 0.1% cannot serve as DOL denominator
    
    # Minimum sample sizes
    min_years_for_growth: int = 2                 # Minimum years for single YoY
    min_years_for_trend: int = 3                  # Minimum years for trajectory classification
    
    # Cash conversion neutral thresholds (canonical)
    cash_conversion_high_threshold: float = 1.0   # OCF / Net Income >= 1.0 indicates full cash coverage
    cash_conversion_low_threshold: float = 0.7    # OCF / Net Income < 0.7 indicates divergence from cash


DEFAULT_THRESHOLDS = IntelligenceThresholds()


class TrendClassification(str, Enum):
    SUSTAINED_GROWTH = "sustained_growth"          # All consecutive YoY > +trend_epsilon
    SUSTAINED_DECLINE = "sustained_decline"        # All consecutive YoY < -trend_epsilon
    STABLE_PLATEAU = "stable_plateau"              # All consecutive |YoY| <= trend_epsilon
    GROWTH_SLOWDOWN = "growth_slowdown"            # All YoY > 0, but decelerating consecutively
    TURNAROUND_RECOVERY = "turnaround_recovery"    # Negative -> Positive value or growth flip
    DOWNTURN_REVERSAL = "downturn_reversal"        # Positive -> Negative value or growth flip
    CYCLICAL_MIXED = "cyclical_mixed"              # Alternating positive and negative growth
    INSUFFICIENT_DATA = "insufficient_data"        # < 3 financial years available


class PatternType(str, Enum):
    MARGIN_EXPANSION = "margin_expansion"
    MARGIN_CONTRACTION = "margin_contraction"
    MARGIN_STABILITY = "margin_stability"
    POSITIVE_OPERATING_LEVERAGE = "positive_operating_leverage"
    NEGATIVE_OPERATING_LEVERAGE = "negative_operating_leverage"
    TOPLINE_BOTTOMLINE_DIVERGENCE = "topline_bottomline_divergence"
    RD_INTENSITY_INCREASE = "rd_intensity_increase"
    RD_INTENSITY_DECREASE = "rd_intensity_decrease"
    CASH_CONVERSION_RATIO = "cash_conversion_ratio"


@dataclass
class OperatingLeverageRecord:
    """Detailed record of a guarded DOL calculation."""
    financial_year: int
    dol_value: Optional[float]
    status: str                                  # "valid", "zero_revenue_base", "zero_growth_denominator", "unstable_negative_base", "missing_operands"
    revenue_growth_pct: Optional[float]
    operating_income_growth_pct: Optional[float]
    formula: str
    explanation: str
    guard_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FinancialPattern:
    """Neutral, factual financial pattern record (no subjective labeling)."""
    pattern_type: PatternType
    relationship_category: str                   # e.g., "margin_dynamics", "operating_leverage", "reinvestment", "cash_conversion"
    company: str
    years: List[int]
    primary_metric: str
    secondary_metric: str
    metric_values: Dict[str, Dict[int, float]]
    factual_statement: str                       # Factual quantitative statement
    quantitative_summary: str
    calculation_records: List[CalculationRecord]
    citations: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pattern_type": self.pattern_type.value,
            "relationship_category": self.relationship_category,
            "company": self.company,
            "years": self.years,
            "primary_metric": self.primary_metric,
            "secondary_metric": self.secondary_metric,
            "metric_values": self.metric_values,
            "factual_statement": self.factual_statement,
            "quantitative_summary": self.quantitative_summary,
            "calculation_records": [c.to_dict() for c in self.calculation_records],
            "citations": self.citations
        }


@dataclass
class TurningPoint:
    """Inflection point or turning point in a financial metric trajectory."""
    financial_year: int
    inflection_type: str                         # "peak", "trough", "profit_turnaround", "loss_downturn"
    prior_value: float
    current_value: float
    prior_growth_rate: Optional[float]
    current_growth_rate: Optional[float]
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrendResult:
    """Multi-year trajectory result for a single company metric."""
    company: str
    metric: str
    years: List[int]
    values_by_year: Dict[int, float]
    unit: str
    classification: TrendClassification
    cagr: Optional[float]                        # None if start/end <= 0
    aagr: Optional[float]                        # None if no consecutive annual intervals
    consecutive_intervals: List[Tuple[int, int]] # Aligned consecutive pairs (y1, y2)
    annual_growth_rates: Dict[int, float]        # Year -> YoY % (only for consecutive years)
    acceleration_by_year: Dict[int, float]       # Year -> Delta YoY %
    turning_points: List[TurningPoint]
    is_accelerating: bool
    summary: str
    calculation_records: List[CalculationRecord]
    provenance: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "company": self.company,
            "metric": self.metric,
            "years": self.years,
            "values_by_year": self.values_by_year,
            "unit": self.unit,
            "classification": self.classification.value,
            "cagr": self.cagr,
            "aagr": self.aagr,
            "consecutive_intervals": self.consecutive_intervals,
            "annual_growth_rates": self.annual_growth_rates,
            "acceleration_by_year": self.acceleration_by_year,
            "turning_points": [tp.to_dict() for tp in self.turning_points],
            "is_accelerating": self.is_accelerating,
            "summary": self.summary,
            "calculation_records": [c.to_dict() for c in self.calculation_records],
            "provenance": self.provenance
        }


@dataclass
class CompanyBenchmarkResult:
    """Peer cohort ranking and comparative outperformance."""
    cohort_name: str
    metric: str
    comparison_years: List[int]
    rankings: List[Dict[str, Any]]               # [{"rank": 1, "company": "Apple", "cagr": 12.5, ...}]
    outperformance_spreads: Dict[str, float]     # Leader delta vs laggard
    cohort_average_cagr: Optional[float]
    cohort_average_margin: Optional[float]
    matrix: List[Dict[str, Any]]
    calculation_records: List[CalculationRecord]
    provenance: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cohort_name": self.cohort_name,
            "metric": self.metric,
            "comparison_years": self.comparison_years,
            "rankings": self.rankings,
            "outperformance_spreads": self.outperformance_spreads,
            "cohort_average_cagr": self.cohort_average_cagr,
            "cohort_average_margin": self.cohort_average_margin,
            "matrix": self.matrix,
            "calculation_records": [c.to_dict() for c in self.calculation_records],
            "provenance": self.provenance
        }


@dataclass
class InsufficientIntelligenceState:
    """Structured response when evidence is insufficient for financial intelligence."""
    company: Optional[str]
    query: str
    reason: str
    available_years: List[int] = field(default_factory=list)
    missing_metrics: List[str] = field(default_factory=list)
    message: str = "Evidence is insufficient to perform multi-year intelligence or pattern detection."

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FinancialIntelligenceResponse:
    """Comprehensive Stage 7 intelligence response schema."""
    query: str
    intent: str                                  # "trend_analysis", "cross_metric_pattern", "peer_benchmarking", "comprehensive"
    companies: List[str]
    metrics: List[str]
    years: List[int]
    status: str                                  # "success", "insufficient_evidence", "ambiguous", "error"
    trend_results: Dict[str, Dict[str, TrendResult]] = field(default_factory=dict)
    detected_patterns: List[FinancialPattern] = field(default_factory=list)
    operating_leverage_records: List[OperatingLeverageRecord] = field(default_factory=list)
    benchmarking_result: Optional[CompanyBenchmarkResult] = None
    aligned_matrix: Optional[List[Dict[str, Any]]] = None
    calculation_records: List[CalculationRecord] = field(default_factory=list)
    extracted_values: List[ExtractedFinancialValue] = field(default_factory=list)
    narrative_explanation: str = ""
    evidence_citations: List[Dict[str, Any]] = field(default_factory=list)
    insufficient_evidence_state: Optional[InsufficientIntelligenceState] = None
    limitations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "intent": self.intent,
            "companies": self.companies,
            "metrics": self.metrics,
            "years": self.years,
            "status": self.status,
            "trend_results": {
                c: {m: tr.to_dict() for m, tr in m_dict.items()}
                for c, m_dict in self.trend_results.items()
            },
            "detected_patterns": [p.to_dict() for p in self.detected_patterns],
            "operating_leverage_records": [ol.to_dict() for ol in self.operating_leverage_records],
            "benchmarking_result": self.benchmarking_result.to_dict() if self.benchmarking_result else None,
            "aligned_matrix": self.aligned_matrix,
            "calculation_records": [cr.to_dict() for cr in self.calculation_records],
            "extracted_values": [ev.to_dict() for ev in self.extracted_values],
            "narrative_explanation": self.narrative_explanation,
            "evidence_citations": self.evidence_citations,
            "insufficient_evidence_state": self.insufficient_evidence_state.to_dict() if self.insufficient_evidence_state else None,
            "limitations": self.limitations
        }
