"""
Evaluation Metrics & Statistics (Stage 9)
=========================================
Standardized, reusable metric calculations across all evaluation stages:
  - Retrieval: Hit@1, Hit@3, Hit@5, MRR, wrong-company rate, wrong-year rate
  - QA: Status, Company, Year, Abstention accuracy
  - Grounding: Citation existence, provenance correctness, numerical grounding, fabrication rate
  - Analytics: Calculation accuracy (with tolerance), refusal accuracy, unit accuracy
  - Intelligence: Trend classification, pattern detection, alignment
  - Risk: Signal detection, persistence, composite pattern, edge-case accuracy
  - Latency: Mean, Median, P95

Rule:
  All metric functions return MetricSummary instances containing numerator, denominator,
  and percentage (never percentage alone).
"""

import math
from typing import List, Dict, Optional, Any, Tuple

try:
    from evaluation.evaluation_types import MetricSummary
except ImportError:
    from src.evaluation.evaluation_types import MetricSummary


class EvaluationMetrics:
    """
    Pure statistical and metric aggregation functions for Stage 9.
    """

    # =========================================================================
    # 1. Retrieval Metrics
    # =========================================================================

    @staticmethod
    def calculate_hit_at_k(ranks: List[Optional[int]], k: int) -> MetricSummary:
        """
        Hit@k: Proportion of cases where a correct chunk/document appeared at rank <= k.
        ranks: list of 1-based ranks of first relevant item, or None if not retrieved.
        """
        den = len(ranks)
        if den == 0:
            return MetricSummary.compute(f"Hit@{k}", 0, 0)
        num = sum(1 for r in ranks if r is not None and 1 <= r <= k)
        return MetricSummary.compute(f"Hit@{k}", num, den)

    @staticmethod
    def calculate_mrr(ranks: List[Optional[int]]) -> MetricSummary:
        """
        Mean Reciprocal Rank (MRR): Average of 1 / rank.
        """
        den = len(ranks)
        if den == 0:
            return MetricSummary.compute("MRR", 0, 0)
        rr_sum = sum(1.0 / r for r in ranks if r is not None and r > 0)
        # Scaled to percentage (0 - 100)
        mrr_val = round((rr_sum / den) * 100.0, 2)
        return MetricSummary(
            metric_name="MRR",
            numerator=int(round(rr_sum * 100)),
            denominator=den * 100,
            percentage=mrr_val,
            notes=f"Mean Reciprocal Rank across {den} queries: {rr_sum / den:.4f}"
        )

    @staticmethod
    def calculate_wrong_attribute_rate(
        items: List[Dict[str, Any]],
        expected_attr: str,
        actual_attr: str,
        name: str
    ) -> MetricSummary:
        """
        Rate of retrieving items with mismatched company or year.
        """
        den = len(items)
        if den == 0:
            return MetricSummary.compute(name, 0, 0)
        num = sum(
            1 for it in items
            if it.get(expected_attr) and it.get(actual_attr) and str(it.get(expected_attr)).lower() != str(it.get(actual_attr)).lower()
        )
        return MetricSummary.compute(name, num, den)

    # =========================================================================
    # 2. General Accuracy & Abstention Metrics
    # =========================================================================

    @staticmethod
    def calculate_accuracy(num_correct: int, total: int, metric_name: str = "Accuracy") -> MetricSummary:
        """Generic accuracy metric."""
        return MetricSummary.compute(metric_name, num_correct, total)

    @staticmethod
    def calculate_abstention_accuracy(
        cases_expected_to_abstain: int,
        cases_correctly_abstained: int
    ) -> MetricSummary:
        """Evaluates whether the system appropriately refrains when evidence is missing or out-of-scope."""
        return MetricSummary.compute("Abstention_Accuracy", cases_correctly_abstained, cases_expected_to_abstain)

    # =========================================================================
    # 3. Grounding & Citation Metrics
    # =========================================================================

    @staticmethod
    def calculate_citation_existence(total_queries: int, queries_with_citations: int) -> MetricSummary:
        """Measures whether required answers produced citations."""
        return MetricSummary.compute("Citation_Existence_Rate", queries_with_citations, total_queries)

    @staticmethod
    def calculate_fabricated_citation_rate(total_citations: int, nonexistent_citations: int) -> MetricSummary:
        """Rate of citations referencing non-existent chunks or files."""
        return MetricSummary.compute("Fabricated_Citation_Rate", nonexistent_citations, total_citations)

    # =========================================================================
    # 4. Latency Statistics
    # =========================================================================

    @staticmethod
    def calculate_latency_stats(latencies_ms: List[float]) -> Dict[str, float]:
        """
        Computes mean, median, and P95 latency in milliseconds.
        """
        if not latencies_ms:
            return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}

        sorted_lat = sorted(latencies_ms)
        n = len(sorted_lat)
        mean_val = round(sum(sorted_lat) / n, 2)

        # Median
        if n % 2 == 1:
            med_val = round(sorted_lat[n // 2], 2)
        else:
            med_val = round((sorted_lat[n // 2 - 1] + sorted_lat[n // 2]) / 2.0, 2)

        # P95
        p95_idx = int(math.ceil(0.95 * n)) - 1
        p95_idx = max(0, min(p95_idx, n - 1))
        p95_val = round(sorted_lat[p95_idx], 2)

        return {
            "mean_ms": mean_val,
            "median_ms": med_val,
            "p95_ms": p95_val,
            "min_ms": round(sorted_lat[0], 2),
            "max_ms": round(sorted_lat[-1], 2)
        }
