"""
Financial Analytics Package (Stage 6)
=====================================
Deterministic financial analytics engine built on top of Stage 5 RAG & EvidencePack.
Provides:
  - Financial metric definitions and canonical aliases
  - Financial number normalizer with unit and sign preservation
  - Deterministic calculations (YoY growth, absolute change, margins, CAGR)
  - Line-item metric extraction from SEC disclosures
  - Multi-company and multi-year comparison matrices
"""

try:
    from analytics.metric_types import FinancialMetricType, METRIC_DEFINITIONS
    from analytics.normalizer import FinancialNumberNormalizer, NormalizedNumber
    from analytics.calculator import DeterministicAnalyticsCalculator, CalculationRecord
    from analytics.extractor import (
        FinancialMetricExtractor,
        ExtractedFinancialValue,
        MissingEvidenceState,
        AmbiguousExtractionState,
        MetricExtractionResponse
    )
    from analytics.multi_company import (
        MultiCompanyComparator,
        MultiCompanyComparisonResult,
        CompanyMetricSeries
    )
    from analytics.analytics_engine import FinancialAnalyticsEngine, FinancialAnalyticsResponse
except ImportError:
    from src.analytics.metric_types import FinancialMetricType, METRIC_DEFINITIONS
    from src.analytics.normalizer import FinancialNumberNormalizer, NormalizedNumber
    from src.analytics.calculator import DeterministicAnalyticsCalculator, CalculationRecord
    from src.analytics.extractor import (
        FinancialMetricExtractor,
        ExtractedFinancialValue,
        MissingEvidenceState,
        AmbiguousExtractionState,
        MetricExtractionResponse
    )
    from src.analytics.multi_company import (
        MultiCompanyComparator,
        MultiCompanyComparisonResult,
        CompanyMetricSeries
    )
    from src.analytics.analytics_engine import FinancialAnalyticsEngine, FinancialAnalyticsResponse

__all__ = [
    "FinancialMetricType",
    "METRIC_DEFINITIONS",
    "FinancialNumberNormalizer",
    "NormalizedNumber",
    "DeterministicAnalyticsCalculator",
    "CalculationRecord",
    "FinancialMetricExtractor",
    "ExtractedFinancialValue",
    "MissingEvidenceState",
    "AmbiguousExtractionState",
    "MetricExtractionResponse",
    "MultiCompanyComparator",
    "MultiCompanyComparisonResult",
    "CompanyMetricSeries",
    "FinancialAnalyticsEngine",
    "FinancialAnalyticsResponse"
]
