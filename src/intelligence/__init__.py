"""
Financial Intelligence Package (Stage 7)
========================================
Higher-level financial intelligence layer built on top of frozen Stages 1-6.
Supports:
  - Multi-year trajectory analysis & consecutive-interval AAGR
  - Guarded Degree of Operating Leverage (DOL)
  - Neutral cross-metric pattern detection
  - Multi-company cohort benchmarking & ranking
  - Non-causal grounded explanations with audit provenance
"""

try:
    from intelligence.intelligence_types import (
        IntelligenceThresholds,
        DEFAULT_THRESHOLDS,
        TrendClassification,
        PatternType,
        OperatingLeverageRecord,
        FinancialPattern,
        TurningPoint,
        TrendResult,
        CompanyBenchmarkResult,
        InsufficientIntelligenceState,
        FinancialIntelligenceResponse
    )
    from intelligence.trend_detector import TrendDetector
    from intelligence.pattern_detector import FinancialPatternDetector
    from intelligence.benchmarker import MultiCompanyBenchmarker
    from intelligence.intelligence_engine import FinancialIntelligenceEngine
except ImportError:
    from src.intelligence.intelligence_types import (
        IntelligenceThresholds,
        DEFAULT_THRESHOLDS,
        TrendClassification,
        PatternType,
        OperatingLeverageRecord,
        FinancialPattern,
        TurningPoint,
        TrendResult,
        CompanyBenchmarkResult,
        InsufficientIntelligenceState,
        FinancialIntelligenceResponse
    )
    from src.intelligence.trend_detector import TrendDetector
    from src.intelligence.pattern_detector import FinancialPatternDetector
    from src.intelligence.benchmarker import MultiCompanyBenchmarker
    from src.intelligence.intelligence_engine import FinancialIntelligenceEngine

__all__ = [
    "IntelligenceThresholds",
    "DEFAULT_THRESHOLDS",
    "TrendClassification",
    "PatternType",
    "OperatingLeverageRecord",
    "FinancialPattern",
    "TurningPoint",
    "TrendResult",
    "CompanyBenchmarkResult",
    "InsufficientIntelligenceState",
    "FinancialIntelligenceResponse",
    "TrendDetector",
    "FinancialPatternDetector",
    "MultiCompanyBenchmarker",
    "FinancialIntelligenceEngine"
]
