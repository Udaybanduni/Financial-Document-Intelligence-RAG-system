"""
Financial Metric Types & Canonical Aliases (Stage 6)
===================================================
Standardizes financial metric definitions for extraction, analysis,
and deterministic arithmetic.
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any


class FinancialMetricType(str, Enum):
    REVENUE = "revenue"
    GROSS_PROFIT = "gross_profit"
    OPERATING_INCOME = "operating_income"
    NET_INCOME = "net_income"
    DILUTED_EPS = "diluted_eps"
    OPERATING_CASH_FLOW = "operating_cash_flow"
    RESEARCH_AND_DEVELOPMENT = "research_and_development"
    SEGMENT_REVENUE = "segment_revenue"
    GROSS_MARGIN = "gross_margin"
    OPERATING_MARGIN = "operating_margin"
    NET_MARGIN = "net_margin"


@dataclass
class MetricDefinition:
    canonical_name: str
    display_name: str
    aliases: List[str]
    is_percentage_margin: bool = False
    numerator_metric: Optional[str] = None
    denominator_metric: Optional[str] = None
    default_unit_type: str = "currency"  # "currency", "percentage", "per_share"
    description: str = ""


METRIC_DEFINITIONS: Dict[FinancialMetricType, MetricDefinition] = {
    FinancialMetricType.REVENUE: MetricDefinition(
        canonical_name="revenue",
        display_name="Total Revenue / Net Sales",
        aliases=[
            "revenue", "total revenue", "net sales", "total net sales",
            "net operating revenues", "revenues", "sales"
        ],
        is_percentage_margin=False,
        default_unit_type="currency",
        description="Top-line sales or operating revenues disclosed by the entity."
    ),
    FinancialMetricType.GROSS_PROFIT: MetricDefinition(
        canonical_name="gross_profit",
        display_name="Gross Profit",
        aliases=[
            "gross profit", "gross margin dollars", "total gross profit"
        ],
        is_percentage_margin=False,
        default_unit_type="currency",
        description="Total revenue minus cost of goods sold/services."
    ),
    FinancialMetricType.OPERATING_INCOME: MetricDefinition(
        canonical_name="operating_income",
        display_name="Operating Income / Operating Profit",
        aliases=[
            "operating income", "operating profit", "income from operations",
            "operating earnings"
        ],
        is_percentage_margin=False,
        default_unit_type="currency",
        description="Earnings before interest, taxes, and non-operating items."
    ),
    FinancialMetricType.NET_INCOME: MetricDefinition(
        canonical_name="net_income",
        display_name="Net Income",
        aliases=[
            "net income", "net earnings", "net loss", "consolidated net income",
            "net income attributable to company"
        ],
        is_percentage_margin=False,
        default_unit_type="currency",
        description="Bottom-line profit after taxes, interest, and all expenses."
    ),
    FinancialMetricType.DILUTED_EPS: MetricDefinition(
        canonical_name="diluted_eps",
        display_name="Diluted Earnings Per Share",
        aliases=[
            "diluted eps", "diluted earnings per share", "earnings per share",
            "diluted net income per share", "eps"
        ],
        is_percentage_margin=False,
        default_unit_type="per_share",
        description="Earnings allocated to each share of diluted common stock."
    ),
    FinancialMetricType.OPERATING_CASH_FLOW: MetricDefinition(
        canonical_name="operating_cash_flow",
        display_name="Cash Flow from Operations",
        aliases=[
            "operating cash flow", "cash flows from operating activities",
            "net cash provided by operating activities", "operating cash flows"
        ],
        is_percentage_margin=False,
        default_unit_type="currency",
        description="Cash generated from core business operations."
    ),
    FinancialMetricType.RESEARCH_AND_DEVELOPMENT: MetricDefinition(
        canonical_name="research_and_development",
        display_name="Research & Development Expense",
        aliases=[
            "research and development", "r&d", "research & development expense",
            "r&d expense"
        ],
        is_percentage_margin=False,
        default_unit_type="currency",
        description="Operating expenditure dedicated to research and development."
    ),
    FinancialMetricType.SEGMENT_REVENUE: MetricDefinition(
        canonical_name="segment_revenue",
        display_name="Segment Revenue",
        aliases=[
            "segment revenue", "aws net sales", "azure revenue",
            "google services revenue", "family of apps revenue", "cloud revenue"
        ],
        is_percentage_margin=False,
        default_unit_type="currency",
        description="Revenue attributed to a specific reporting segment."
    ),
    FinancialMetricType.GROSS_MARGIN: MetricDefinition(
        canonical_name="gross_margin",
        display_name="Gross Margin",
        aliases=[
            "gross margin", "gross margin percentage", "gross profit margin"
        ],
        is_percentage_margin=True,
        numerator_metric="gross_profit",
        denominator_metric="revenue",
        default_unit_type="percentage",
        description="(Gross Profit / Revenue) * 100"
    ),
    FinancialMetricType.OPERATING_MARGIN: MetricDefinition(
        canonical_name="operating_margin",
        display_name="Operating Margin",
        aliases=[
            "operating margin", "operating margin percentage", "operating profit margin"
        ],
        is_percentage_margin=True,
        numerator_metric="operating_income",
        denominator_metric="revenue",
        default_unit_type="percentage",
        description="(Operating Income / Revenue) * 100"
    ),
    FinancialMetricType.NET_MARGIN: MetricDefinition(
        canonical_name="net_margin",
        display_name="Net Profit Margin",
        aliases=[
            "net margin", "net profit margin", "net income margin"
        ],
        is_percentage_margin=True,
        numerator_metric="net_income",
        denominator_metric="revenue",
        default_unit_type="percentage",
        description="(Net Income / Revenue) * 100"
    )
}
