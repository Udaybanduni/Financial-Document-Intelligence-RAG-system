"""
Risk Intelligence Types & Centralized Thresholds (Stage 8)
==========================================================
Defines the core data structures, enums, centralized thresholds,
and response schemas for the Stage 8 Risk & Trend Intelligence layer.

Guarantees:
  - Centralized analytical thresholds via RiskIntelligenceThresholds: Zero hardcoded thresholds.
  - Guarded Cash Conversion Ratio: Explicitly guarded for Net Income > 0; non-positive earnings
    return structured non-deficit states.
  - Margin Squeeze with revenue_flat_epsilon: Eliminates scattered 0.0 checks.
  - Volatility sample size guard: Requires min_intervals_for_volatility = 3.
  - Neutral signal-aggregation tiers: Deterministic categories describing observed combinations;
    never evaluative distress or default probabilities.
  - Auditable RiskIncidenceComparison: Coverage-transparent cohort ordering without claiming
    absolute safety.
  - Complete provenance preservation linking signals to SEC filings, chunks, and calculations.
"""

from enum import Enum
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any, Tuple, Union

try:
    from analytics.metric_types import FinancialMetricType
    from analytics.calculator import CalculationRecord
    from analytics.extractor import ExtractedFinancialValue
except ImportError:
    from src.analytics.metric_types import FinancialMetricType
    from src.analytics.calculator import CalculationRecord
    from src.analytics.extractor import ExtractedFinancialValue


@dataclass(frozen=True)
class RiskIntelligenceThresholds:
    """Centralized analytical thresholds and constants for Stage 8 Risk Intelligence."""
    # Top-line contraction thresholds (YoY percentage)
    revenue_contraction_epsilon: float = 1.0           # Contraction <= -1.0% triggers signal
    revenue_severe_contraction_threshold: float = 10.0 # Contraction <= -10.0% triggers severe signal
    revenue_flat_epsilon: float = 1.0                  # Revenue growth >= -1.0% considered flat/growing for margin squeeze (canonical)
    
    # Margin compression thresholds (basis points)
    margin_compression_threshold_bps: float = 50.0     # Delta <= -50 bps triggers margin compression
    margin_severe_compression_bps: float = 150.0       # Delta <= -150 bps triggers severe compression (canonical)
    
    # Profitability contraction thresholds (YoY percentage)
    profit_contraction_epsilon: float = 1.0            # Contraction <= -1.0% triggers profit deterioration
    
    # Operating cash flow thresholds
    cash_flow_contraction_epsilon: float = 1.0         # Contraction <= -1.0% triggers OCF contraction
    cash_conversion_deficit_threshold: float = 0.60    # OCF / NI < 0.60x triggers conversion deficit (when NI > 0)
    
    # Reinvestment mismatch thresholds
    rd_growth_overhang_threshold: float = 5.0          # R&D growth >= +5% while revenue <= 0%
    
    # Growth volatility thresholds (Corrected sample size)
    growth_volatility_sigma_threshold: float = 15.0    # Growth rate standard deviation >= 15 pp
    min_intervals_for_volatility: int = 3              # Minimum consecutive growth intervals required (canonical, >= 4 years)
    
    # Acceleration & momentum thresholds
    acceleration_epsilon: float = 1.0                  # Delta YoY % difference for acceleration
    
    # Minimum sample sizes
    min_years_for_persistence: int = 2                 # Minimum consecutive intervals for persistence


DEFAULT_RISK_THRESHOLDS = RiskIntelligenceThresholds()


class RiskSignalType(str, Enum):
    # Top-line signals
    REVENUE_CONTRACTION = "revenue_contraction"
    REVENUE_SEVERE_CONTRACTION = "revenue_severe_contraction"

    # Margin signals
    MARGIN_COMPRESSION = "margin_compression"
    MARGIN_SEVERE_COMPRESSION = "margin_severe_compression"

    # Profitability signals
    OPERATING_INCOME_CONTRACTION = "operating_income_contraction"
    OPERATING_LOSS_EXPANSION = "operating_loss_expansion"
    OPERATING_PROFIT_DOWNTURN = "operating_profit_downturn"
    NET_INCOME_CONTRACTION = "net_income_contraction"
    NET_LOSS_EXPANSION = "net_loss_expansion"
    NET_PROFIT_DOWNTURN = "net_profit_downturn"

    # Cash flow signals
    OPERATING_CASH_FLOW_CONTRACTION = "operating_cash_flow_contraction"
    NEGATIVE_OPERATING_CASH_FLOW = "negative_operating_cash_flow"
    CASH_CONVERSION_DEFICIT = "cash_conversion_deficit"

    # Reinvestment & structural signals
    REINVESTMENT_OVERHANG = "reinvestment_overhang"
    GROWTH_VOLATILITY = "growth_volatility"


class RiskPersistenceType(str, Enum):
    EMERGING = "emerging"                          # Active in year t, but not in year t-1
    PERSISTENT = "persistent"                      # Active in both year t-1 and year t
    ACCELERATING_DETERIORATION = "accelerating"    # Active in both, and |g_t| > |g_{t-1}| + accel_eps
    MODERATING_DETERIORATION = "moderating"        # Active in both, and |g_t| < |g_{t-1}| - accel_eps
    RESOLVED_TO_RECOVERY = "resolved"              # Active in year t-1, but cleared in year t
    INSUFFICIENT_HISTORY = "insufficient_history"  # < 2 consecutive intervals available


class CompositeRiskType(str, Enum):
    TRIPLE_STATEMENT_CONTRACTION = "triple_statement_contraction"
    MARGIN_SQUEEZE_COMPOUND = "margin_squeeze_compound"
    PROFIT_CASH_DISCONNECT = "profit_cash_disconnect"
    COST_STICKINESS_DELEVERAGING = "cost_stickiness_deleveraging"


class RiskSeverityTier(str, Enum):
    """Deterministic signal-aggregation categories describing observed signal combinations."""
    TIER_1_MONITORED = "tier_1_monitored"    # Isolated single-metric or single-year signal
    TIER_2_ELEVATED = "tier_2_elevated"      # Persistent multi-year contraction or compound 2-metric signal
    TIER_3_COMPOUND = "tier_3_compound"      # Multi-statement contraction or operating loss expansion


@dataclass
class RiskProvenance:
    """Full source provenance tracking a detected risk signal back to SEC filing evidence."""
    chunk_id: str
    company: str
    document_year: int
    financial_year: int
    section: str
    pages: List[int]
    source_file: str
    raw_token: str
    raw_value: float
    unit: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CashConversionRecord:
    """Guarded evaluation record of the Cash Conversion Ratio (OCF / NI)."""
    financial_year: int
    net_income: float
    operating_cash_flow: float
    ratio: Optional[float]
    status: str                                  # "valid_positive_earnings", "undefined_negative_earnings_base", "undefined_zero_earnings_base"
    is_deficit: bool
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GrowthVolatilityRecord:
    """Evaluation record of multi-year growth rate volatility."""
    metric_name: str
    consecutive_intervals_count: int
    annual_growth_rates: Dict[int, float]
    mean_growth_rate: Optional[float]
    sigma_growth: Optional[float]
    status: str                                  # "valid_calculated", "insufficient_sample_size"
    is_volatile: bool
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AtomicRiskSignal:
    """Deterministic financial deterioration signal for a single metric or margin."""
    signal_type: RiskSignalType
    company: str
    financial_year: int
    prior_year: Optional[int]
    metric_name: str
    metric_value: float
    prior_value: Optional[float]
    unit: str
    delta_value: Optional[float]
    delta_percentage: Optional[float]
    delta_bps: Optional[float]
    threshold_applied: float
    factual_statement: str
    calculation_records: List[CalculationRecord]
    provenance: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "signal_type": self.signal_type.value,
            "company": self.company,
            "financial_year": self.financial_year,
            "prior_year": self.prior_year,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "prior_value": self.prior_value,
            "unit": self.unit,
            "delta_value": self.delta_value,
            "delta_percentage": self.delta_percentage,
            "delta_bps": self.delta_bps,
            "threshold_applied": self.threshold_applied,
            "factual_statement": self.factual_statement,
            "calculation_records": [c.to_dict() for c in self.calculation_records],
            "provenance": self.provenance
        }


@dataclass
class RiskPersistenceRecord:
    """Tracking of a risk signal across multi-year consecutive intervals."""
    signal_type: RiskSignalType
    company: str
    evaluated_years: List[int]
    persistence_type: RiskPersistenceType
    consecutive_years_count: int
    annual_deltas: Dict[int, float]
    acceleration_delta: Optional[float]
    factual_summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "signal_type": self.signal_type.value,
            "company": self.company,
            "evaluated_years": self.evaluated_years,
            "persistence_type": self.persistence_type.value,
            "consecutive_years_count": self.consecutive_years_count,
            "annual_deltas": self.annual_deltas,
            "acceleration_delta": self.acceleration_delta,
            "factual_summary": self.factual_summary
        }


@dataclass
class CompositeRiskPattern:
    """Cross-metric compound risk pattern aggregating multiple financial signals."""
    composite_type: CompositeRiskType
    company: str
    financial_year: int
    contributing_signals: List[RiskSignalType]
    metrics_involved: List[str]
    factual_description: str
    quantitative_justification: str
    severity_tier: RiskSeverityTier
    calculation_records: List[CalculationRecord]
    provenance: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "composite_type": self.composite_type.value,
            "company": self.company,
            "financial_year": self.financial_year,
            "contributing_signals": [s.value for s in self.contributing_signals],
            "metrics_involved": self.metrics_involved,
            "factual_description": self.factual_description,
            "quantitative_justification": self.quantitative_justification,
            "severity_tier": self.severity_tier.value,
            "calculation_records": [c.to_dict() for c in self.calculation_records],
            "provenance": self.provenance
        }


@dataclass
class CompanyRiskProfile:
    """Comprehensive company risk profile combining atomic signals, persistence, and composites."""
    company: str
    evaluated_years: List[int]
    reporting_years_coverage_count: int
    active_signals: List[AtomicRiskSignal]
    persistence_records: List[RiskPersistenceRecord]
    composite_patterns: List[CompositeRiskPattern]
    max_severity_tier: Optional[RiskSeverityTier]
    cash_conversion_status: str                 # "valid_positive_earnings", "undefined_negative_earnings_base", "undefined_zero_earnings_base"
    summary_statement: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "company": self.company,
            "evaluated_years": self.evaluated_years,
            "reporting_years_coverage_count": self.reporting_years_coverage_count,
            "active_signals": [s.to_dict() for s in self.active_signals],
            "persistence_records": [p.to_dict() for p in self.persistence_records],
            "composite_patterns": [cp.to_dict() for cp in self.composite_patterns],
            "max_severity_tier": self.max_severity_tier.value if self.max_severity_tier else None,
            "cash_conversion_status": self.cash_conversion_status,
            "summary_statement": self.summary_statement
        }


@dataclass
class RiskIncidenceComparison:
    """Auditable cross-company risk incidence comparison."""
    cohort_name: str
    comparison_years: List[int]
    company_profiles: Dict[str, CompanyRiskProfile]
    ordering_description: str                    # "ranking by observed risk-signal incidence within the evaluated cohort"
    incidence_rankings: List[Dict[str, Any]]
    cohort_incidence_matrix: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cohort_name": self.cohort_name,
            "comparison_years": self.comparison_years,
            "company_profiles": {c: p.to_dict() for c, p in self.company_profiles.items()},
            "ordering_description": self.ordering_description,
            "incidence_rankings": self.incidence_rankings,
            "cohort_incidence_matrix": self.cohort_incidence_matrix
        }


@dataclass
class FinancialRiskIntelligenceResponse:
    """End-to-end response schema for Stage 8 Risk & Trend Intelligence queries."""
    query: str
    intent: str                                  # "risk_signal_detection", "risk_persistence", "composite_risk", "peer_risk_comparison"
    companies: List[str]
    evaluated_years: List[int]
    status: str                                  # "success", "insufficient_evidence", "ambiguous", "error"
    company_profiles: Dict[str, CompanyRiskProfile]
    risk_incidence_comparison: Optional[RiskIncidenceComparison]
    narrative_explanation: str
    evidence_citations: List[Dict[str, Any]]
    insufficient_evidence_state: Optional[Any] = None
    limitations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "intent": self.intent,
            "companies": self.companies,
            "evaluated_years": self.evaluated_years,
            "status": self.status,
            "company_profiles": {c: p.to_dict() for c, p in self.company_profiles.items()},
            "risk_incidence_comparison": self.risk_incidence_comparison.to_dict() if self.risk_incidence_comparison else None,
            "narrative_explanation": self.narrative_explanation,
            "evidence_citations": self.evidence_citations,
            "insufficient_evidence_state": self.insufficient_evidence_state,
            "limitations": self.limitations
        }
