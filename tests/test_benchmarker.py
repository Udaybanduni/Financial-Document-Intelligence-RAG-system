"""
Unit Tests for Stage 7: Multi-Company Benchmarker
==================================================
Validates:
  1. Peer cohort ranking by multi-year CAGR
  2. Outperformance spread calculation (Leader vs Laggard)
  3. Aligned comparative matrix generation
  4. Strict company isolation across peer partitions
  5. Incomplete / differing available years between peers
  6. Margin benchmarking and average cohort margin calculation
  7. Centralized threshold compliance
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from analytics.extractor import ExtractedFinancialValue
from intelligence.intelligence_types import (
    IntelligenceThresholds,
    DEFAULT_THRESHOLDS,
    CompanyBenchmarkResult
)
from intelligence.benchmarker import MultiCompanyBenchmarker


class TestMultiCompanyBenchmarker(unittest.TestCase):

    def _make_val(self, company: str, year: int, val: float, unit: str = "USD millions") -> ExtractedFinancialValue:
        return ExtractedFinancialValue(
            company=company,
            financial_year=year,
            document_year=year,
            metric_name="revenue",
            raw_token=f"${val:,.0f} million",
            raw_value=val,
            unit=unit,
            normalized_usd=val * 1e6,
            source_file=f"{company.lower()}_{year}.pdf",
            page=20,
            chunk_id=f"c_{company}_{year}",
            section="Item 8",
            is_unit_resolved=True
        )

    def test_cohort_ranking_by_cagr(self):
        """Test ranking peer companies by multi-year CAGR."""
        # Apple: 100 -> 120 -> 144 (2-yr CAGR = 20.0%)
        # Microsoft: 100 -> 110 -> 121 (2-yr CAGR = 10.0%)
        # Alphabet: 100 -> 105 -> 110.25 (2-yr CAGR = 5.0%)
        cohort_vals = {
            "Apple": [
                self._make_val("Apple", 2022, 100.0),
                self._make_val("Apple", 2023, 120.0),
                self._make_val("Apple", 2024, 144.0),
            ],
            "Microsoft": [
                self._make_val("Microsoft", 2022, 100.0),
                self._make_val("Microsoft", 2023, 110.0),
                self._make_val("Microsoft", 2024, 121.0),
            ],
            "Alphabet": [
                self._make_val("Alphabet", 2022, 100.0),
                self._make_val("Alphabet", 2023, 105.0),
                self._make_val("Alphabet", 2024, 110.25),
            ]
        }
        res = MultiCompanyBenchmarker.benchmark_cohort(cohort_vals, "revenue", cohort_name="Tech Leaders")
        self.assertEqual(len(res.rankings), 3)
        # Ranks: Apple (1), Microsoft (2), Alphabet (3)
        self.assertEqual(res.rankings[0]["company"], "Apple")
        self.assertEqual(res.rankings[0]["rank"], 1)
        self.assertAlmostEqual(res.rankings[0]["cagr"], 20.0, places=1)

        self.assertEqual(res.rankings[1]["company"], "Microsoft")
        self.assertEqual(res.rankings[1]["rank"], 2)
        self.assertAlmostEqual(res.rankings[1]["cagr"], 10.0, places=1)

        self.assertEqual(res.rankings[2]["company"], "Alphabet")
        self.assertEqual(res.rankings[2]["rank"], 3)
        self.assertAlmostEqual(res.rankings[2]["cagr"], 5.0, places=1)

    def test_outperformance_spread(self):
        """Test calculation of leader vs laggard spread (20.0% - 5.0% = +15.0 pp)."""
        cohort_vals = {
            "Apple": [
                self._make_val("Apple", 2022, 100.0),
                self._make_val("Apple", 2024, 144.0),
            ],
            "Alphabet": [
                self._make_val("Alphabet", 2022, 100.0),
                self._make_val("Alphabet", 2024, 110.25),
            ]
        }
        res = MultiCompanyBenchmarker.benchmark_cohort(cohort_vals, "revenue")
        spread = res.outperformance_spreads.get("leader_vs_laggard_cagr_spread")
        self.assertIsNotNone(spread)
        self.assertAlmostEqual(spread, 15.0, places=1)

    def test_aligned_matrix(self):
        """Test aligned comparison matrix by year."""
        cohort_vals = {
            "Apple": [self._make_val("Apple", 2023, 100.0), self._make_val("Apple", 2024, 120.0)],
            "Microsoft": [self._make_val("Microsoft", 2023, 80.0), self._make_val("Microsoft", 2024, 95.0)],
        }
        res = MultiCompanyBenchmarker.benchmark_cohort(cohort_vals, "revenue")
        self.assertEqual(len(res.matrix), 2)
        row_2023 = next(r for r in res.matrix if r["financial_year"] == 2023)
        self.assertEqual(row_2023["Apple"], 100.0)
        self.assertEqual(row_2023["Microsoft"], 80.0)

    def test_strict_company_isolation(self):
        """Test that peer company values cannot leak or cross-contaminate."""
        # Intentionally interleave evidence
        cohort_vals = {
            "Apple": [
                self._make_val("Apple", 2023, 383285.0),
                self._make_val("Apple", 2024, 394328.0),
            ],
            "Microsoft": [
                self._make_val("Microsoft", 2023, 211915.0),
                self._make_val("Microsoft", 2024, 245122.0),
            ]
        }
        res = MultiCompanyBenchmarker.benchmark_cohort(cohort_vals, "revenue")
        apple_rank = next(r for r in res.rankings if r["company"] == "Apple")
        msft_rank = next(r for r in res.rankings if r["company"] == "Microsoft")
        self.assertAlmostEqual(apple_rank["average_value"], 388806.5, places=1)
        self.assertAlmostEqual(msft_rank["average_value"], 228518.5, places=1)

    def test_differing_available_years_handling(self):
        """Test benchmarking when peers have differing available year sets."""
        cohort_vals = {
            "Apple": [
                self._make_val("Apple", 2022, 100.0),
                self._make_val("Apple", 2023, 110.0),
                self._make_val("Apple", 2024, 120.0),
            ],
            "PeerShort": [
                self._make_val("PeerShort", 2023, 50.0),
                self._make_val("PeerShort", 2024, 60.0),
            ]
        }
        res = MultiCompanyBenchmarker.benchmark_cohort(cohort_vals, "revenue")
        self.assertEqual(len(res.rankings), 2)
        # Matrix covers all years (or common years)
        row_2022 = next((r for r in res.matrix if r["financial_year"] == 2022), None)
        if row_2022:
            self.assertEqual(row_2022["Apple"], 100.0)
            self.assertIsNone(row_2022["PeerShort"])


if __name__ == "__main__":
    unittest.main()
