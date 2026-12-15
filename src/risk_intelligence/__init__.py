"""
Risk & Trend Intelligence Package (Stage 8)
===========================================
Deterministic risk intelligence layer built on top of frozen Stages 1-7.
Supports:
  - Atomic financial risk signals (mild/severe contractions, margin compressions, loss expansions)
  - Guarded cash conversion ratio (strictly when Net Income > 0)
  - Multi-year risk persistence & acceleration dynamics
  - Cross-metric composite patterns (triple contraction, flat-epsilon margin squeeze, profit-cash disconnect)
  - Deterministic, neutral signal-aggregation categories (Tier 1, Tier 2, Tier 3)
  - Auditable RiskIncidenceComparison with coverage transparency
  - Non-causal grounded narrative synthesis with SEC audit provenance
"""

try:
    from risk_intelligence.risk_types import (
        RiskIntelligenceThresholds,
        DEFAULT_RISK_THRESHOLDS,
        RiskSignalType,
        RiskPersistenceType,
        CompositeRiskType,
        RiskSeverityTier,
        RiskProvenance,
        CashConversionRecord,
        GrowthVolatilityRecord,
        AtomicRiskSignal,
        RiskPersistenceRecord,
        CompositeRiskPattern,
        CompanyRiskProfile,
        RiskIncidenceComparison,
        FinancialRiskIntelligenceResponse
    )
    from risk_intelligence.signal_detector import FinancialRiskSignalDetector
    from risk_intelligence.persistence_analyzer import RiskPersistenceAnalyzer
    from risk_intelligence.composite_analyzer import CompositeRiskAnalyzer
    from risk_intelligence.cross_company_risk import CrossCompanyRiskBenchmarker
    from risk_intelligence.risk_engine import RiskIntelligenceEngine
except ImportError:
    from src.risk_intelligence.risk_types import (
        RiskIntelligenceThresholds,
        DEFAULT_RISK_THRESHOLDS,
        RiskSignalType,
        RiskPersistenceType,
        CompositeRiskType,
        RiskSeverityTier,
        RiskProvenance,
        CashConversionRecord,
        GrowthVolatilityRecord,
        AtomicRiskSignal,
        RiskPersistenceRecord,
        CompositeRiskPattern,
        CompanyRiskProfile,
        RiskIncidenceComparison,
        FinancialRiskIntelligenceResponse
    )
    from src.risk_intelligence.signal_detector import FinancialRiskSignalDetector
    from src.risk_intelligence.persistence_analyzer import RiskPersistenceAnalyzer
    from src.risk_intelligence.composite_analyzer import CompositeRiskAnalyzer
    from src.risk_intelligence.cross_company_risk import CrossCompanyRiskBenchmarker
    from src.risk_intelligence.risk_engine import RiskIntelligenceEngine

__all__ = [
    "RiskIntelligenceThresholds",
    "DEFAULT_RISK_THRESHOLDS",
    "RiskSignalType",
    "RiskPersistenceType",
    "CompositeRiskType",
    "RiskSeverityTier",
    "RiskProvenance",
    "CashConversionRecord",
    "GrowthVolatilityRecord",
    "AtomicRiskSignal",
    "RiskPersistenceRecord",
    "CompositeRiskPattern",
    "CompanyRiskProfile",
    "RiskIncidenceComparison",
    "FinancialRiskIntelligenceResponse",
    "FinancialRiskSignalDetector",
    "RiskPersistenceAnalyzer",
    "CompositeRiskAnalyzer",
    "CrossCompanyRiskBenchmarker",
    "RiskIntelligenceEngine"
]
