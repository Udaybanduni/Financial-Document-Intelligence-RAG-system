"""
Unit Tests for Stage 10: UI & Application Layer Foundation (Phase 1)
===================================================================
Validates:
  - DashboardService dynamic metadata resolution (11 companies, 36 docs, 5676 pages, 13390 chunks)
  - Company coverage DataFrame structure and integrity
  - Financial, Citation, and Response formatters
  - Session state helpers
  - Application configuration constants
  - Service facade safety and error handling
"""

import os
import sys
import unittest
import pandas as pd

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")

for p in [_repo_root, _src_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from app.config import (
        PAGES,
        PAGE_ICONS,
        SUPPORTED_COMPANIES,
        SUPPORTED_YEARS,
        CHUNK_STATISTICS_PATH,
        DATASET_SUMMARY_PATH
    )
    from app.services.dashboard_service import DashboardService, CorpusOverview, CompanySummary
    from app.services.qa_service import QAService
    from app.services.analytics_service import AnalyticsService
    from app.services.intelligence_service import IntelligenceService
    from app.services.risk_service import RiskService
    from app.formatters.financial import FinancialFormatter
    from app.formatters.citations import CitationFormatter
    from app.formatters.responses import ResponseFormatter
    from app.state.session_state import AppState
except ImportError:
    from src.app.config import (
        PAGES,
        PAGE_ICONS,
        SUPPORTED_COMPANIES,
        SUPPORTED_YEARS,
        CHUNK_STATISTICS_PATH,
        DATASET_SUMMARY_PATH
    )
    from src.app.services.dashboard_service import DashboardService, CorpusOverview, CompanySummary
    from src.app.services.qa_service import QAService
    from src.app.services.analytics_service import AnalyticsService
    from src.app.services.intelligence_service import IntelligenceService
    from src.app.services.risk_service import RiskService
    from src.app.formatters.financial import FinancialFormatter
    from src.app.formatters.citations import CitationFormatter
    from src.app.formatters.responses import ResponseFormatter
    from src.app.state.session_state import AppState


class TestUIAppFoundation(unittest.TestCase):

    def test_dashboard_service_corpus_overview(self):
        """Verifies that dynamic corpus overview resolves accurate metadata values."""
        overview: CorpusOverview = DashboardService.get_corpus_overview()

        self.assertEqual(overview.total_companies, 11)
        self.assertEqual(overview.total_documents, 36)
        self.assertEqual(overview.total_pages, 5676)
        self.assertEqual(overview.total_chunks, 13390)
        self.assertEqual(overview.total_vectors, 13390)

    def test_dashboard_service_company_summaries(self):
        """Verifies that company breakdown covers all 11 companies with non-zero pages and chunks."""
        companies = DashboardService.get_companies_summary()
        self.assertEqual(len(companies), 11)

        comp_names = [c.name for c in companies]
        for expected in SUPPORTED_COMPANIES:
            self.assertIn(expected, comp_names)

        for c in companies:
            self.assertGreater(c.documents_count, 0)
            self.assertGreater(c.pages_count, 0)
            self.assertGreater(c.chunks_count, 0)
            self.assertTrue(len(c.document_years) > 0)

    def test_dashboard_service_coverage_dataframe(self):
        """Verifies coverage DataFrame generation for table rendering."""
        df: pd.DataFrame = DashboardService.get_coverage_dataframe()
        self.assertFalse(df.empty)
        self.assertEqual(len(df), 11)
        expected_cols = [
            "Company",
            "SEC 10-K Filings",
            "Total Pages",
            "Indexed Chunks",
            "Total Word Count",
            "Filing Years",
            "Financial Years Covered"
        ]
        for col in expected_cols:
            self.assertIn(col, df.columns)

    def test_dashboard_service_insights_and_risks(self):
        """Verifies quick insights and risk highlights lists."""
        insights = DashboardService.get_quick_insights()
        self.assertGreaterEqual(len(insights), 3)
        for ins in insights:
            self.assertIn("title", ins)
            self.assertIn("detail", ins)
            self.assertIn("badge", ins)

        risks = DashboardService.get_recent_risk_highlights()
        self.assertGreaterEqual(len(risks), 3)
        for r in risks:
            self.assertIn("company", r)
            self.assertIn("signal", r)
            self.assertIn("severity", r)

    def test_financial_formatter(self):
        """Verifies currency, percentage, and ratio formatting."""
        self.assertEqual(FinancialFormatter.format_currency(383285.0), "$383,285.0 M")
        self.assertEqual(FinancialFormatter.format_currency(1500000.0), "$1.50 T")
        self.assertEqual(FinancialFormatter.format_currency(None), "N/A")

        self.assertEqual(FinancialFormatter.format_percentage(12.5), "+12.50%")
        self.assertEqual(FinancialFormatter.format_percentage(-2.8), "-2.80%")
        self.assertEqual(FinancialFormatter.format_percentage(None), "N/A")

        self.assertEqual(FinancialFormatter.format_ratio(1.456), "1.46x")
        self.assertEqual(FinancialFormatter.format_ratio(None), "N/A")

    def test_citation_formatter(self):
        """Verifies citation string and evidence markdown rendering."""
        sample_cit = {
            "company": "Apple",
            "financial_year": 2023,
            "section": "Item 8",
            "pages": [32],
            "chunk_id": "chunk_apple_2023_01"
        }
        cit_str = CitationFormatter.format_citation_string(sample_cit)
        self.assertIn("Apple", cit_str)
        self.assertIn("FY2023", cit_str)
        self.assertIn("Page 32", cit_str)
        self.assertIn("chunk_apple_2023_01", cit_str)

        ev_md = CitationFormatter.render_evidence_markdown(
            {"company": "Apple", "financial_year": 2023, "text": "Net sales was $383,285 million."},
            index=1
        )
        self.assertIn("Evidence #1", ev_md)
        self.assertIn("Net sales was $383,285 million.", ev_md)

    def test_response_formatter_status_badges(self):
        """Verifies response status badge rendering."""
        self.assertIn("GROUNDED", ResponseFormatter.get_status_badge("success"))
        self.assertIn("INSUFFICIENT EVIDENCE", ResponseFormatter.get_status_badge("abstain"))
        self.assertIn("AMBIGUOUS", ResponseFormatter.get_status_badge("ambiguous"))
        self.assertIn("REFUSAL", ResponseFormatter.get_status_badge("refusal"))

    def test_service_facades_safety(self):
        """Verifies that uninitialized service facades handle calls safely without crashing."""
        qa_svc = QAService(qa_engine=None)
        res_qa = qa_svc.query("What was revenue?")
        self.assertIn("query", res_qa)
        self.assertIn("answer", res_qa)

        an_svc = AnalyticsService(analytics_engine=None)
        res_an = an_svc.analyze("YoY revenue")
        self.assertEqual(res_an["status"], "pending_integration")

        it_svc = IntelligenceService(intelligence_engine=None)
        res_it = it_svc.analyze_trend("Trend")
        self.assertEqual(res_it["status"], "pending_integration")

        rk_svc = RiskService(risk_engine=None)
        res_rk = rk_svc.assess_risk("Risk")
        self.assertEqual(res_rk["status"], "pending_integration")

    def test_navigation_config(self):
        """Verifies navigation configuration keys and icons completeness."""
        self.assertIn("DASHBOARD", PAGES)
        self.assertIn("ASK_DOCUMENTS", PAGES)
        self.assertIn("FINANCIAL_ANALYSIS", PAGES)
        self.assertIn("COMPANY_COMPARISON", PAGES)
        self.assertIn("RISK_TRENDS", PAGES)
        self.assertIn("EVIDENCE_SOURCES", PAGES)

        for page_name in PAGES.values():
            self.assertIn(page_name, PAGE_ICONS)


if __name__ == "__main__":
    unittest.main()
