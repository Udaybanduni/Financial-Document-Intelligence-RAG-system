"""
Unit and Integration Tests for Stage 10: Company Comparison (Phase 4)
=====================================================================
Validates all 16 required Phase 4 scenarios using the real Stage 6 MultiCompanyComparator:
   1. Apple vs Microsoft revenue comparison
   2. Apple vs Microsoft operating income comparison
   3. Multi-year comparison (2022–2024)
   4. Growth comparison (YoY growth and absolute changes)
   5. Same-company rejection (including corporate aliases)
   6. Missing company evidence handling
   7. Missing year evidence handling (unsupported test years)
   8. Ambiguous evidence handling
   9. Unit alignment across magnitudes (billion vs million)
  10. Incompatible unit refusal (percentage vs currency)
  11. Provenance preservation and 12-field matrix rendering
  12. Comparison table formatting (primary and multi-year matrix)
  13. Chart dataset generation
  14. KPI card formatting (values, differences, growth spread)
  15. Invalid input handling (empty strings, empty years list)
  16. Backend error handling and graceful degradation
"""

import os
import sys
import unittest
import pandas as pd

# Add repo root and src/
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
for p in [_repo_root, _src_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from app.services.comparison_service import ComparisonService
    from app.formatters.comparison import ComparisonFormatter
    from app.state.session_state import AppState, SessionStateManager
    from analytics.multi_company import MultiCompanyComparator, MultiCompanyComparisonResult
    from rag.evidence import EvidenceItem
except ImportError:
    from src.app.services.comparison_service import ComparisonService
    from src.app.formatters.comparison import ComparisonFormatter
    from src.app.state.session_state import AppState, SessionStateManager
    from src.analytics.multi_company import MultiCompanyComparator, MultiCompanyComparisonResult
    from src.rag.evidence import EvidenceItem


class TestCompanyComparisonPhase4(unittest.TestCase):
    """Complete Stage 10 Phase 4 test suite validating real Stage 6 MultiCompanyComparator integration."""

    @classmethod
    def setUpClass(cls):
        cls.service = ComparisonService()

    def test_01_apple_vs_microsoft_revenue_comparison(self):
        """Scenario 1: Verifies Apple vs Microsoft single/multi-year revenue comparison."""
        res = self.service.compare(
            company_a="Apple",
            company_b="Microsoft",
            metric="Revenue",
            years=[2023, 2024]
        )

        self.assertEqual(res.get("status"), "success")
        self.assertEqual(res.get("common_unit"), "$ million")
        self.assertIn("Apple", res.get("companies"))
        self.assertIn("Microsoft", res.get("companies"))

        comp_table = res.get("comparison_table", [])
        self.assertEqual(len(comp_table), 2)

        # FY2024 checks
        row_2024 = next(r for r in comp_table if r.get("financial_year") == 2024)
        self.assertEqual(row_2024["Apple"], 383285.0)
        self.assertEqual(row_2024["Microsoft"], 245122.0)
        self.assertEqual(row_2024["difference"], 138163.0)
        self.assertEqual(row_2024["ratio"], 1.56)

        # FY2023 checks
        row_2023 = next(r for r in comp_table if r.get("financial_year") == 2023)
        self.assertEqual(row_2023["Apple"], 394328.0)
        self.assertEqual(row_2023["Microsoft"], 211915.0)
        self.assertEqual(row_2023["difference"], 182413.0)
        self.assertEqual(row_2023["ratio"], 1.86)

    def test_02_apple_vs_microsoft_operating_income_comparison(self):
        """Scenario 2: Verifies Apple vs Microsoft operating income comparison."""
        res = self.service.compare(
            company_a="Apple",
            company_b="Microsoft",
            metric="Operating Income",
            years=[2023, 2024]
        )

        self.assertEqual(res.get("status"), "success")
        comp_table = res.get("comparison_table", [])
        row_2024 = next(r for r in comp_table if r.get("financial_year") == 2024)
        self.assertEqual(row_2024["Apple"], 123216.0)
        self.assertEqual(row_2024["Microsoft"], 109433.0)
        self.assertEqual(row_2024["difference"], 13783.0)
        self.assertEqual(row_2024["ratio"], 1.13)

    def test_03_multi_year_comparison(self):
        """Scenario 3: Verifies 3-year multi-year comparison (2022, 2023, 2024) and CAGR."""
        res = self.service.compare(
            company_a="Apple",
            company_b="Microsoft",
            metric="Revenue",
            years=[2022, 2023, 2024]
        )

        self.assertEqual(res.get("status"), "success")
        comp_table = res.get("comparison_table", [])
        self.assertEqual(len(comp_table), 3)

        years_found = [r.get("financial_year") for r in comp_table]
        self.assertEqual(years_found, [2022, 2023, 2024])

        # Verify Stage 6 multi-year CAGR calculations are generated
        calc_records = res.get("calculation_records", [])
        cagr_recs = [c for c in calc_records if c.get("calculation_type") == "cagr"]
        self.assertEqual(len(cagr_recs), 2)  # One for Apple, one for Microsoft

        apple_cagr = next(c for c in cagr_recs if "Apple" in " ".join(c.get("context_notes", [])))
        # Apple revenue: 365,817 in 2022 to 383,285 in 2024 -> ~2.36% CAGR
        self.assertAlmostEqual(apple_cagr.get("result_value"), 2.36, places=1)

        msft_cagr = next(c for c in cagr_recs if "Microsoft" in " ".join(c.get("context_notes", [])))
        # Microsoft revenue: 198,270 in 2022 to 245,122 in 2024 -> ~11.19% CAGR
        self.assertAlmostEqual(msft_cagr.get("result_value"), 11.19, places=1)

    def test_04_growth_comparison(self):
        """Scenario 4: Verifies deterministic YoY growth and absolute change records."""
        res = self.service.compare(
            company_a="Apple",
            company_b="Microsoft",
            metric="Revenue",
            years=[2023, 2024]
        )

        calc_records = res.get("calculation_records", [])
        yoy_recs = [c for c in calc_records if c.get("calculation_type") == "yoy_growth"]
        self.assertEqual(len(yoy_recs), 2)

        apple_yoy = next(c for c in yoy_recs if "Apple" in " ".join(c.get("context_notes", [])))
        msft_yoy = next(c for c in yoy_recs if "Microsoft" in " ".join(c.get("context_notes", [])))

        # Apple: -2.8%
        self.assertAlmostEqual(apple_yoy.get("result_value"), -2.80, places=1)
        # Microsoft: +15.67%
        self.assertAlmostEqual(msft_yoy.get("result_value"), 15.67, places=1)

    def test_05_same_company_rejection(self):
        """Scenario 5: Verifies same-company inputs (including canonical aliases) are rejected."""
        # Exact same company name
        res1 = self.service.compare(
            company_a="Apple",
            company_b="Apple",
            metric="Revenue",
            years=[2024]
        )
        self.assertEqual(res1.get("status"), "invalid_input")
        self.assertIn("two different companies", res1.get("narrative_summary"))

        # Canonical alias mapping (e.g. AAPL -> Apple)
        res2 = self.service.compare(
            company_a="Apple",
            company_b="AAPL",
            metric="Revenue",
            years=[2024]
        )
        self.assertEqual(res2.get("status"), "invalid_input")
        self.assertIn("two different companies", res2.get("narrative_summary"))

    def test_06_missing_company_evidence(self):
        """Scenario 6: Verifies missing company evidence returns structured missing state."""
        res = self.service.compare(
            company_a="Apple",
            company_b="NonExistentCorp",
            metric="Revenue",
            years=[2024]
        )

        self.assertEqual(res.get("status"), "missing")
        self.assertIn("Insufficient Comparative Evidence", res.get("narrative_summary"))
        missing_states = res.get("missing_evidence", {})
        self.assertIn("NonExistentCorp", missing_states)

    def test_07_missing_year_evidence(self):
        """Scenario 7: Verifies missing year evidence (e.g. 2011/2012) surfaces clean safeguard."""
        res = self.service.compare(
            company_a="Apple",
            company_b="Microsoft",
            metric="Revenue",
            years=[2011, 2012]
        )

        self.assertEqual(res.get("status"), "missing")
        self.assertIn("Insufficient Comparative Evidence", res.get("narrative_summary"))

    def test_08_ambiguous_evidence(self):
        """Scenario 8: Verifies ambiguous extraction evidence does not fabricate arbitrary values."""
        # Using Apple Ambiguous Demo fixture where conflicting candidate numbers are reported
        res = self.service.compare(
            company_a="Apple (Ambiguous Evidence Demo)",
            company_b="Microsoft",
            metric="Revenue",
            years=[2024]
        )
        # Stage 6 will report ambiguous or missing for Apple candidate
        self.assertIn(res.get("status"), ["missing", "ambiguous", "error"])
        self.assertIn("Insufficient Comparative Evidence", res.get("narrative_summary"))

    def test_09_unit_alignment(self):
        """Scenario 9: Verifies unit alignment across billions and millions (Amazon vs Tesla)."""
        item_amzn = EvidenceItem(
            chunk_id="chunk_amzn_bil",
            company="Amazon",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Financial Statements",
            pages=[50],
            text="Total net sales: $120.5 billion in 2024",
            source_file="Amazon_2024_10k.pdf"
        )
        item_tsla = EvidenceItem(
            chunk_id="chunk_tsla_mil",
            company="Tesla",
            document_year=2024,
            financial_year=2024,
            section="Item 8. Financial Statements",
            pages=[60],
            text="Total revenues: $95,000 million in 2024",
            source_file="tesla_2024.pdf"
        )

        res = self.service.compare(
            company_a="Amazon",
            company_b="Tesla",
            metric="Revenue",
            years=[2024],
            unified_evidence=[item_amzn, item_tsla]
        )

        self.assertEqual(res.get("status"), "success")
        self.assertEqual(res.get("common_unit"), "$ million")
        row = res.get("comparison_table")[0]
        # $120.5B normalized to $120,500M
        self.assertEqual(row["Amazon"], 120500.0)
        self.assertEqual(row["Tesla"], 95000.0)
        self.assertEqual(row["difference"], 25500.0)

    def test_10_incompatible_unit_refusal(self):
        """Scenario 10: Verifies percentage vs currency units trigger structured refusal."""
        item_pct = EvidenceItem(
            chunk_id="c_pct",
            company="Apple",
            document_year=2024,
            financial_year=2024,
            section="Item 7",
            pages=[1],
            text="Gross margin was 44.5% in 2024",
            source_file="a.pdf"
        )
        item_usd = EvidenceItem(
            chunk_id="c_usd",
            company="Microsoft",
            document_year=2024,
            financial_year=2024,
            section="Item 8",
            pages=[1],
            text="Revenues were $245,122 million in 2024",
            source_file="m.pdf"
        )

        res = self.service.compare(
            company_a="Apple",
            company_b="Microsoft",
            metric="mixed",
            years=[2024],
            unified_evidence=[item_pct, item_usd]
        )

        self.assertEqual(res.get("status"), "error")
        self.assertIn("Safeguard Enforced", res.get("narrative_summary"))
        self.assertIn("percentage", res.get("narrative_summary").lower())

    def test_11_provenance_preservation(self):
        """Scenario 11: Verifies complete 12-field provenance preservation across all companies."""
        res = self.service.compare(
            company_a="Apple",
            company_b="Microsoft",
            metric="Revenue",
            years=[2024]
        )

        prov = res.get("provenance", [])
        self.assertGreaterEqual(len(prov), 2)
        prov_companies = {p.get("company") for p in prov}
        self.assertTrue({"Apple", "Microsoft"}.issubset(prov_companies))

        df_prov = ComparisonFormatter.format_provenance_table(prov)
        self.assertFalse(df_prov.empty)
        required_cols = [
            "Company", "Financial Year", "Document Year", "Metric Name",
            "Raw Token", "Raw Value", "Unit", "Normalized USD",
            "Source File", "Page", "Chunk ID", "Section"
        ]
        for col in required_cols:
            self.assertIn(col, df_prov.columns)

    def test_12_comparison_table_generation(self):
        """Scenario 12: Verifies primary and multi-year comparison table generation."""
        res = self.service.compare(
            company_a="Apple",
            company_b="Microsoft",
            metric="Revenue",
            years=[2023, 2024]
        )

        # 1. Primary table
        df_prim = ComparisonFormatter.format_primary_comparison_table(res)
        self.assertEqual(len(df_prim), 4)  # 2 companies * 2 years
        self.assertEqual(list(df_prim.columns), ["Company", "Financial Year", "Metric", "Value", "Unit"])

        # 2. Multi-year matrix
        df_multi = ComparisonFormatter.format_multi_year_comparison_table(res)
        self.assertEqual(len(df_multi), 2)
        self.assertIn("Financial Year", df_multi.columns)
        self.assertIn("Apple", df_multi.columns)
        self.assertIn("Microsoft", df_multi.columns)
        self.assertIn("Difference", df_multi.columns)
        self.assertIn("Ratio", df_multi.columns)

    def test_13_chart_data_generation(self):
        """Scenario 13: Verifies charting dataset generation indexed by Financial Year."""
        res = self.service.compare(
            company_a="Apple",
            company_b="Microsoft",
            metric="Revenue",
            years=[2022, 2023, 2024]
        )

        df_chart = ComparisonFormatter.format_chart_data(res)
        self.assertFalse(df_chart.empty)
        self.assertEqual(len(df_chart), 3)
        self.assertIn("Apple", df_chart.columns)
        self.assertIn("Microsoft", df_chart.columns)
        self.assertEqual(df_chart.index.name, "Financial Year")

    def test_14_kpi_card_formatting(self):
        """Scenario 14: Verifies KPI summary cards formatting (values, differences, growth spread)."""
        res = self.service.compare(
            company_a="Apple",
            company_b="Microsoft",
            metric="Revenue",
            years=[2023, 2024]
        )

        cards = ComparisonFormatter.format_kpi_cards(res)
        self.assertGreaterEqual(len(cards), 3)

        labels = [c["label"] for c in cards]
        self.assertTrue(any("Apple" in l for l in labels))
        self.assertTrue(any("Microsoft" in l for l in labels))
        self.assertTrue(any("Difference" in l for l in labels))

        # Check growth spread card presence
        spread_card = next((c for c in cards if c["label"] == "Growth Spread"), None)
        self.assertIsNotNone(spread_card)
        # Apple (-2.8%) - Microsoft (+15.67%) = -18.47% spread
        self.assertIn("%", spread_card["value"])

    def test_15_invalid_input_handling(self):
        """Scenario 15: Verifies invalid inputs (empty strings, empty years) return clean responses."""
        # Empty company
        res_empty = self.service.compare(
            company_a="",
            company_b="Microsoft",
            metric="Revenue",
            years=[2024]
        )
        self.assertEqual(res_empty.get("status"), "invalid_input")

        # Empty metric
        res_no_metric = self.service.compare(
            company_a="Apple",
            company_b="Microsoft",
            metric="",
            years=[2024]
        )
        self.assertEqual(res_no_metric.get("status"), "invalid_input")

        # Empty years
        res_no_years = self.service.compare(
            company_a="Apple",
            company_b="Microsoft",
            metric="Revenue",
            years=[]
        )
        self.assertEqual(res_no_years.get("status"), "invalid_input")

    def test_16_backend_error_handling(self):
        """Scenario 16: Verifies backend exceptions degrade gracefully into error responses."""
        # Unresolved units trigger ValueError in Stage 6
        unresolved_item = EvidenceItem(
            chunk_id="chunk_unresolved",
            company="Apple",
            document_year=2024,
            financial_year=2024,
            section="Item 8",
            pages=[1],
            text="Revenues were 383,285 in 2024",
            source_file="a.pdf"
        )
        msft_item = EvidenceItem(
            chunk_id="chunk_msft",
            company="Microsoft",
            document_year=2024,
            financial_year=2024,
            section="Item 8",
            pages=[1],
            text="Revenues were $245,122 million in 2024",
            source_file="m.pdf"
        )

        res = self.service.compare(
            company_a="Apple",
            company_b="Microsoft",
            metric="Revenue",
            years=[2024],
            unified_evidence=[unresolved_item, msft_item]
        )

        self.assertEqual(res.get("status"), "error")
        self.assertIn("Safeguard Enforced", res.get("narrative_summary"))
        self.assertIn("unresolved unit", res.get("narrative_summary").lower())

    def test_17_session_state_helpers(self):
        """Scenario 17: Verifies session state getters and setters for Phase 4."""
        SessionStateManager.init()
        SessionStateManager.set_comparison_company_a("Tesla")
        SessionStateManager.set_comparison_company_b("Nvidia")
        SessionStateManager.set_comparison_metric("Gross Profit")
        SessionStateManager.set_comparison_years([2023, 2024])
        SessionStateManager.set_comparison_type("Growth")

        self.assertEqual(SessionStateManager.get_comparison_company_a(), "Tesla")
        self.assertEqual(SessionStateManager.get_comparison_company_b(), "Nvidia")
        self.assertEqual(SessionStateManager.get_comparison_metric(), "Gross Profit")
        self.assertEqual(SessionStateManager.get_comparison_years(), [2023, 2024])
        self.assertEqual(SessionStateManager.get_comparison_type(), "Growth")


if __name__ == "__main__":
    unittest.main()
