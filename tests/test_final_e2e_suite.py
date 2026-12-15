"""
Comprehensive Final E2E Test Suite (Stage 10 - Final Acceptance)
=================================================================
Validates the complete end-to-end user journeys, cross-module integrations,
evidence isolation, deterministic calculations, abstention safeguards,
performance baselines, and UI resilience without modifying frozen backends.

Matrix Coverage:
  - E2E-01: Application Startup & Page Registration
  - E2E-02: Dashboard Metrics & Corpus Inventory
  - E2E-03: Ask Documents / RAG & Grounded Citations & Abstention
  - E2E-04: Financial Analysis (YoY -2.80%, Margin 32.15%, CAGR +2.36%, Unsupported Abstention)
  - E2E-05: Company Comparison (Apple vs Microsoft FY2024 Variance $138,163M, Self-Comparison, Missing Years)
  - E2E-06: Risk & Trends (Trajectory, Classification, Turning Points, Neutrality, Unsupported History)
  - E2E-07: Centralized Evidence & Sources (Multi-source Provenance & 5-Block Audit Cards)
  - E2E-08: Cross-Company Isolation (Apple vs Microsoft vs Amazon)
  - E2E-09: Year Isolation (2022, 2023, 2024 Strict Temporal Partitioning)
  - E2E-10: Abstention & Anti-Hallucination Guardrails
  - E2E-11: UI Error Handling & Traceback Prevention
  - E2E-12: Sequential Multi-Page Navigation
  - E2E-13: Full Provenance Chain Audit (PDF -> Chunk -> Math -> UI)
"""

import os
import sys
import unittest
import pandas as pd

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
_ui_dir = os.path.join(_repo_root, "ui")

# Ensure app package resolves to src/app
sys.path = [p for p in sys.path if os.path.abspath(p) != _ui_dir]
for p in [_repo_root, _src_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from streamlit.testing.v1 import AppTest
from app.config import PAGES, PAGE_ICONS, SUPPORTED_COMPANIES, SUPPORTED_YEARS
from app.services.dashboard_service import DashboardService
from app.services.qa_service import QAService
from app.services.analytics_service import AnalyticsService
from app.services.comparison_service import ComparisonService
from app.services.intelligence_service import IntelligenceService
from app.services.risk_service import RiskService
from app.services.evidence_service import EvidenceService
from app.formatters.evidence import EvidenceFormatter
from app.formatters.risk_trends import RiskTrendsFormatter
from app.state.session_state import AppState


class TestFinalE2ESuite(unittest.TestCase):
    """Complete Stage 10 Final Acceptance E2E Test Suite."""

    @classmethod
    def setUpClass(cls):
        AppState.init()

    # ----------------------------------------------------
    # E2E-01 — APPLICATION STARTUP
    # ----------------------------------------------------
    def test_e2e_01_application_startup(self):
        """E2E-01: Verifies Streamlit app startup, sidebar presence, and 6 active routes."""
        at = AppTest.from_file(os.path.join(_ui_dir, "app.py"), default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"Startup error: {at.exception}")

        # Check all 6 pages are registered in configuration
        expected_routes = [
            "DASHBOARD", "ASK_DOCUMENTS", "FINANCIAL_ANALYSIS",
            "COMPANY_COMPARISON", "RISK_TRENDS", "EVIDENCE_SOURCES"
        ]
        for route in expected_routes:
            self.assertIn(route, PAGES)
            self.assertIn(PAGES[route], PAGE_ICONS)

    # ----------------------------------------------------
    # E2E-02 — DASHBOARD
    # ----------------------------------------------------
    def test_e2e_02_dashboard_metrics(self):
        """E2E-02: Verifies dashboard corpus telemetry (11 companies, 36 PDFs, 5676 pages, 13390 chunks)."""
        stats = DashboardService.get_corpus_overview()
        self.assertEqual(stats.total_companies, 11)
        self.assertEqual(stats.total_documents, 36)
        self.assertEqual(stats.total_pages, 5676)
        self.assertEqual(stats.total_chunks, 13390)

        cov_df = DashboardService.get_coverage_dataframe()
        self.assertIsInstance(cov_df, pd.DataFrame)
        self.assertEqual(len(cov_df), 11)

    # ----------------------------------------------------
    # E2E-03 — ASK DOCUMENTS / RAG
    # ----------------------------------------------------
    def test_e2e_03_ask_documents_rag(self):
        """E2E-03: Verifies RAG query execution, grounded citations, and unsupported abstention."""
        service = QAService()

        # 1. Valid Apple Query
        res_apple = service.query("What was Apple's total revenue in 2024?", company_filter="Apple")
        self.assertFalse(res_apple.get("abstained", False))
        self.assertTrue(len(res_apple.get("answer", "")) > 0)
        self.assertTrue(len(res_apple.get("citations", [])) > 0 or len(res_apple.get("evidence", [])) > 0)

        # 2. Valid Microsoft Query - must only contain Microsoft
        res_msft = service.query("What was Microsoft's revenue in 2024?", company_filter="Microsoft")
        self.assertFalse(res_msft.get("abstained", False))
        for c in res_msft.get("citations", []):
            self.assertEqual(c.get("company"), "Microsoft")

        # 3. Unsupported Company (Netflix) - must structurally abstain
        res_nflx = service.query("What was Netflix's revenue in 2024?", company_filter="Netflix")
        self.assertTrue(res_nflx.get("abstained", False) or "not available" in res_nflx.get("answer", "").lower())

    # ----------------------------------------------------
    # E2E-04 — FINANCIAL ANALYSIS
    # ----------------------------------------------------
    def test_e2e_04_financial_analysis(self):
        """E2E-04: Verifies YoY (-2.80%), Margin (32.15%), CAGR (+2.36%), and unsupported year abstention."""
        service = AnalyticsService()

        # 1. Apple Revenue YoY (2023 -> 2024) -> Expected: -2.80%
        res_yoy = service.analyze_parameters("Apple", "Revenue", "YoY Growth", [2023, 2024])
        self.assertEqual(res_yoy.get("status"), "success")
        calc_yoy = res_yoy["calculation_records"][0]
        self.assertAlmostEqual(calc_yoy["result_value"], -2.80, places=1)
        self.assertIn("((2024 - 2023) / abs(2023)) * 100", calc_yoy["formula"])

        # 2. Apple Operating Margin (2024) -> Expected: 32.15%
        res_margin = service.analyze_parameters("Apple", "Operating Margin", "Single Metric", [2024])
        self.assertEqual(res_margin.get("status"), "success")
        calc_margin = res_margin["calculation_records"][0]
        self.assertAlmostEqual(calc_margin["result_value"], 32.15, places=2)

        # 3. Apple Revenue CAGR (2022 -> 2024) -> Expected: +2.36%
        res_cagr = service.analyze_parameters("Apple", "Revenue", "CAGR", [2022, 2024])
        self.assertEqual(res_cagr.get("status"), "success")
        calc_cagr = res_cagr["calculation_records"][0]
        self.assertAlmostEqual(calc_cagr["result_value"], 2.36, places=2)

        # 4. Unsupported Year (2011 -> 2012) -> Structured Abstention
        res_unsupported = service.analyze_parameters("Apple", "Revenue", "YoY Growth", [2011, 2012])
        self.assertIn(res_unsupported.get("status"), ["missing", "insufficient_evidence", "error", "missing_evidence"])

    # ----------------------------------------------------
    # E2E-05 — COMPANY COMPARISON
    # ----------------------------------------------------
    def test_e2e_05_company_comparison(self):
        """E2E-05: Verifies Apple vs Microsoft FY2024 variance ($138,163M), self-comparison, and missing years."""
        service = ComparisonService()

        # 1. Apple vs Microsoft FY2024 Revenue Comparison
        res = service.compare("Apple", "Microsoft", "Revenue", [2023, 2024], "Absolute Value")
        self.assertEqual(res.get("status"), "success")
        table = res.get("comparison_table", [])
        self.assertEqual(len(table), 2)
        row_2024 = [r for r in table if r["financial_year"] == 2024][0]
        self.assertEqual(row_2024["Apple"], 383285.0)
        self.assertEqual(row_2024["Microsoft"], 245122.0)
        self.assertEqual(row_2024["difference"], 138163.0)

        # 2. Same-Company Comparison (Apple vs Apple) -> Invalid input warning
        res_same = service.compare("Apple", "Apple", "Revenue", [2023, 2024])
        self.assertEqual(res_same.get("status"), "invalid_input")

        # 3. Missing Years (2011, 2012) -> Structured insufficient evidence
        res_missing = service.compare("Apple", "Microsoft", "Revenue", [2011, 2012])
        self.assertIn(res_missing.get("status"), ["missing", "insufficient_evidence", "invalid_input", "missing_evidence"])

    # ----------------------------------------------------
    # E2E-06 — RISK & TRENDS
    # ----------------------------------------------------
    def test_e2e_06_risk_and_trends(self):
        """E2E-06: Verifies multi-year trend classification, risk signals, neutrality, and insufficient history."""
        # 1. Stage 7 Intelligence Trend
        intel_service = IntelligenceService()
        intel_res = intel_service.analyze_parameters("Apple", "Revenue", [2022, 2023, 2024])
        self.assertEqual(intel_res.get("status"), "success")
        trend = intel_res["trend_results"]["Apple"]["revenue"]
        self.assertEqual(trend["classification"], "cyclical_mixed")
        self.assertAlmostEqual(trend["cagr"], 2.36, places=1)
        self.assertEqual(len(trend["turning_points"]), 1)

        # 2. Stage 8 Risk Signals & Persistence
        risk_service = RiskService()
        risk_res = risk_service.assess_risk_parameters("Apple", [2022, 2023, 2024])
        self.assertEqual(risk_res.get("status"), "success")
        profile = risk_res["company_profiles"]["Apple"]
        self.assertTrue(len(profile["active_signals"]) > 0)
        self.assertTrue(len(profile["persistence_records"]) > 0)

        # 3. Neutral Terminology Safeguard (zero bankruptcy/default/rating)
        narrative = risk_res.get("narrative_explanation", "").lower()
        forbidden = ["bankruptcy", "default probability", "financial health score", "investment recommendation", "credit rating"]
        for word in forbidden:
            self.assertNotIn(word, narrative)

        # 4. Insufficient History Safeguard (2011-2012)
        intel_safeguard = intel_service.analyze_parameters("Apple", "Revenue", [2011, 2012])
        self.assertEqual(intel_safeguard.get("status"), "insufficient_evidence")
        risk_safeguard = risk_service.assess_risk_parameters("Apple", [2011, 2012])
        self.assertEqual(risk_safeguard.get("status"), "insufficient_evidence")

    # ----------------------------------------------------
    # E2E-07 — EVIDENCE & SOURCES
    # ----------------------------------------------------
    def test_e2e_07_evidence_sources_aggregation(self):
        """E2E-07: Verifies centralized evidence catalog aggregation, normalization, and 5-block card."""
        # Load corpus evidence for Apple 2024
        evidence_items = EvidenceService.get_corpus_evidence("Apple", 2024)
        self.assertTrue(len(evidence_items) > 0)
        first_item = evidence_items[0]

        # Verify all mandatory fields are present
        mandatory_fields = [
            "company", "financial_year", "document_year", "metric",
            "raw_token", "raw_value", "unit", "normalized_usd",
            "source_file", "section", "pages", "chunk_id", "text"
        ]
        for field in mandatory_fields:
            self.assertIn(field, first_item)

        # Render 5-block card HTML
        card_html = EvidenceFormatter.render_evidence_card_html(first_item, index=1)
        self.assertIn("Source Metadata", card_html)
        self.assertIn("Financial Values & Metric", card_html)
        self.assertIn("Verbatim SEC Disclosure Snippet", card_html)
        self.assertIn("Calculation Lineage", card_html)
        self.assertIn("Retrieval & Telemetry", card_html)

    # ----------------------------------------------------
    # E2E-08 — CROSS-COMPANY ISOLATION
    # ----------------------------------------------------
    def test_e2e_08_cross_company_isolation(self):
        """E2E-08: Verifies strict company evidence isolation across Apple, Microsoft, and Amazon."""
        # Apple evidence contains only Apple
        apple_ev = EvidenceService.get_corpus_evidence("Apple")
        for ev in apple_ev:
            self.assertEqual(ev["company"], "Apple")

        # Microsoft evidence contains only Microsoft
        msft_ev = EvidenceService.get_corpus_evidence("Microsoft")
        for ev in msft_ev:
            self.assertEqual(ev["company"], "Microsoft")

        # Amazon evidence contains only Amazon
        amzn_ev = EvidenceService.get_corpus_evidence("Amazon")
        for ev in amzn_ev:
            self.assertEqual(ev["company"], "Amazon")

    # ----------------------------------------------------
    # E2E-09 — YEAR ISOLATION
    # ----------------------------------------------------
    def test_e2e_09_year_isolation(self):
        """E2E-09: Verifies strict temporal partitioning across 2022, 2023, and 2024."""
        service = AnalyticsService()
        for yr in [2022, 2023, 2024]:
            res = service.analyze_parameters("Apple", "Revenue", "Single Metric", [yr])
            self.assertEqual(res.get("status"), "success")
            for val in res.get("extracted_values", []):
                self.assertEqual(val.get("financial_year"), yr)

    # ----------------------------------------------------
    # E2E-10 — ABSTENTION & ANTI-HALLUCINATION
    # ----------------------------------------------------
    def test_e2e_10_abstention_and_anti_hallucination(self):
        """E2E-10: Verifies structured refusal without invented metrics, citations, or entities."""
        # Unsupported company
        qa_service = QAService()
        res_unknown = qa_service.query("What was Spotify's 2024 revenue?", company_filter="Spotify")
        self.assertTrue(res_unknown.get("abstained", False) or "not available" in res_unknown.get("answer", "").lower())

        # Unsupported metric
        res_bad_metric = AnalyticsService().analyze_parameters("Apple", "Cryptocurrency Holdings", "Single Metric", [2024])
        self.assertIn(res_bad_metric.get("status"), ["missing", "missing_evidence", "error", "insufficient_evidence"])

    # ----------------------------------------------------
    # E2E-11 — UI ERROR HANDLING & TRACEBACK PREVENTION
    # ----------------------------------------------------
    def test_e2e_11_ui_error_handling(self):
        """E2E-11: Confirms robust error handling with zero raw Python tracebacks displayed."""
        at = AppTest.from_file(os.path.join(_ui_dir, "app.py"), default_timeout=30)
        at.run()
        for md in at.markdown:
            val = str(md.value)
            self.assertNotIn("Traceback (most recent call last)", val)
            self.assertNotIn("ZeroDivisionError", val)
            self.assertNotIn("KeyError:", val)
            self.assertNotIn("TypeError:", val)

    # ----------------------------------------------------
    # E2E-12 — SEQUENTIAL MULTI-PAGE NAVIGATION
    # ----------------------------------------------------
    def test_e2e_12_sequential_navigation(self):
        """E2E-12: Verifies smooth sequential navigation across all 6 pages."""
        pages = [
            "Dashboard", "Ask Documents", "Financial Analysis",
            "Company Comparison", "Risk & Trends", "Evidence & Sources",
            "Dashboard"
        ]
        at = AppTest.from_file(os.path.join(_ui_dir, "app.py"), default_timeout=30)
        at.run()
        radio = at.sidebar.radio[0]

        for p in pages:
            matching_opt = [opt for opt in radio.options if p in opt]
            self.assertTrue(len(matching_opt) > 0)
            radio.set_value(matching_opt[0])
            at.run()
            self.assertFalse(at.exception, f"Navigation failure on {p}: {at.exception}")

    # ----------------------------------------------------
    # E2E-13 — COMPLETE PROVENANCE CHAIN AUDIT
    # ----------------------------------------------------
    def test_e2e_13_provenance_chain_audit(self):
        """E2E-13: Verifies complete unbroken provenance chain for Apple 2024 Revenue."""
        analytics = AnalyticsService().analyze_parameters("Apple", "Revenue", "Single Metric", [2024])
        self.assertEqual(analytics.get("status"), "success")
        values = analytics.get("extracted_values", [])
        self.assertTrue(len(values) > 0)

        chain = values[0]
        # 1. Source file
        self.assertEqual(chain["source_file"], "Apple_2024_10k.pdf")
        # 2. Page anchor
        self.assertEqual(chain["page"], 45)
        # 3. SEC Section
        self.assertEqual(chain["section"], "Item 8. Consolidated Statements of Operations")
        # 4. Chunk ID
        self.assertEqual(chain["chunk_id"], "chunk_apple_audited_ops")
        # 5. Entity & Year
        self.assertEqual(chain["company"], "Apple")
        self.assertEqual(chain["financial_year"], 2024)
        self.assertEqual(chain["document_year"], 2024)
        # 6. Raw Disclosed Value
        self.assertEqual(chain["raw_value"], 383285.0)
        self.assertEqual(chain["unit"], "million")


if __name__ == "__main__":
    unittest.main()
