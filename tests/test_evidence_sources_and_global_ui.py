"""
Unit and Integration Tests for Stage 10: Evidence & Sources & Global UX (Phase 6)
=================================================================================
Validates centralized evidence service, provenance formatters, and global UI integration:
  1. Evidence normalization across all provenance structures (14-field schema)
  2. Extraction from RAG / Ask Documents response packs
  3. Extraction from Financial Analysis responses and calculation records
  4. Extraction from Company Comparison responses
  5. Extraction from Stage 7 Intelligence & Stage 8 Risk profiles
  6. Direct corpus filing inventory & chunk retrieval
  7. 5-block evidence card rendering (Source, Evidence, Value, Calculation, Retrieval)
  8. High-density overview table formatting
  9. Full 6-page navigation routing & canonical page registration
 10. Centralized session state persistence
 11. Empty, missing-evidence, and error state resilience
 12. Complete page renderer initialization safety
"""

import os
import sys
import unittest
from unittest.mock import MagicMock
import pandas as pd

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
for p in [_repo_root, _src_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from app.config import PAGES, PAGE_ICONS, SUPPORTED_COMPANIES, SUPPORTED_YEARS
    from app.services.evidence_service import EvidenceService
    from app.formatters.evidence import EvidenceFormatter
    from app.formatters import (
        FinancialFormatter, CitationFormatter, ResponseFormatter,
        ComparisonFormatter, RiskTrendsFormatter
    )
    from app.state.session_state import AppState, SessionStateManager
    from rag.evidence import EvidenceItem, EvidencePack
    from ui.views.dashboard_view import render_dashboard
    from ui.views.ask_documents_view import render_ask_documents
    from ui.views.financial_analysis_view import render_financial_analysis
    from ui.views.company_comparison_view import render_company_comparison
    from ui.views.risk_trends_view import render_risk_trends
    from ui.views.evidence_sources_view import render_evidence_sources
except ImportError:
    from src.app.config import PAGES, PAGE_ICONS, SUPPORTED_COMPANIES, SUPPORTED_YEARS
    from src.app.services.evidence_service import EvidenceService
    from src.app.formatters.evidence import EvidenceFormatter
    from src.app.formatters import (
        FinancialFormatter, CitationFormatter, ResponseFormatter,
        ComparisonFormatter, RiskTrendsFormatter
    )
    from src.app.state.session_state import AppState, SessionStateManager
    from src.rag.evidence import EvidenceItem, EvidencePack
    from ui.views.dashboard_view import render_dashboard
    from ui.views.ask_documents_view import render_ask_documents
    from ui.views.financial_analysis_view import render_financial_analysis
    from ui.views.company_comparison_view import render_company_comparison
    from ui.views.risk_trends_view import render_risk_trends
    from ui.views.evidence_sources_view import render_evidence_sources


class TestEvidenceSourcesAndGlobalUI(unittest.TestCase):
    """Stage 10 Phase 6 test suite validating centralized audit trail and global UX."""

    def test_01_evidence_normalization_schema(self):
        """Scenario 1: Normalizes an evidence record into the standard 14-field audit schema."""
        raw_item = {
            "company": "Apple",
            "financial_year": 2024,
            "document_year": 2024,
            "metric_name": "revenue",
            "raw_token": "$ 383,285",
            "raw_value": 383285.0,
            "unit": "million",
            "normalized_usd": 383285000000.0,
            "source_file": "Apple_2024_10k.pdf",
            "section": "Item 8. Consolidated Statements of Operations",
            "pages": [45],
            "chunk_id": "chunk_apple_audited_ops",
            "text": "Total net sales $ 383,285",
            "rerank_score": 0.942
        }

        rec = EvidenceService.normalize_record(raw_item, source_engine="Test Engine")
        self.assertEqual(rec["company"], "Apple")
        self.assertEqual(rec["financial_year"], 2024)
        self.assertEqual(rec["document_year"], 2024)
        self.assertEqual(rec["metric"], "revenue")
        self.assertEqual(rec["raw_token"], "$ 383,285")
        self.assertEqual(rec["raw_value"], 383285.0)
        self.assertEqual(rec["unit"], "million")
        self.assertEqual(rec["normalized_usd"], 383285000000.0)
        self.assertEqual(rec["source_file"], "Apple_2024_10k.pdf")
        self.assertEqual(rec["section"], "Item 8. Consolidated Statements of Operations")
        self.assertEqual(rec["pages"], [45])
        self.assertEqual(rec["chunk_id"], "chunk_apple_audited_ops")
        self.assertEqual(rec["text"], "Total net sales $ 383,285")
        self.assertEqual(rec["rerank_score"], 0.942)
        self.assertEqual(rec["source_engine"], "Test Engine")

    def test_02_extract_from_rag_response(self):
        """Scenario 2: Extracts evidence records from RAG query response."""
        mock_item = EvidenceItem(
            chunk_id="chunk_rag_1",
            text="Revenue increased 2% to $383,285 million in 2024.",
            company="Apple",
            document_year=2024,
            financial_year=2024,
            section="Item 7",
            pages=[32],
            source_file="apple_10k.pdf",
            rerank_score=0.88
        )
        mock_pack = EvidencePack(
            query="Apple 2024 revenue",
            parsed_query={},
            filters={},
            evidence=[mock_item]
        )
        mock_response = MagicMock(evidence_pack=mock_pack, citations=[])

        extracted = EvidenceService.extract_from_rag_response(mock_response)
        self.assertEqual(len(extracted), 1)
        self.assertEqual(extracted[0]["chunk_id"], "chunk_rag_1")
        self.assertEqual(extracted[0]["company"], "Apple")
        self.assertEqual(extracted[0]["source_engine"], "Ask Documents (RAG)")

    def test_03_extract_from_analytics_result(self):
        """Scenario 3: Extracts provenance and calculation record from Financial Analysis."""
        analytics_res = {
            "status": "success",
            "calculation_record": {
                "calculation_type": "yoy_growth",
                "formula": "((2024 - 2023) / 2023) * 100",
                "result_value": 7.79,
                "result_unit": "%"
            },
            "provenance": [
                {
                    "company": "Apple",
                    "financial_year": 2024,
                    "metric_name": "revenue",
                    "raw_token": "$ 383,285",
                    "raw_value": 383285.0,
                    "unit": "million",
                    "source_file": "apple_2024.pdf",
                    "section": "Item 8",
                    "chunk_id": "chunk_apple_2024"
                }
            ]
        }
        extracted = EvidenceService.extract_from_analytics_result(analytics_res)
        self.assertEqual(len(extracted), 1)
        self.assertEqual(extracted[0]["company"], "Apple")
        self.assertEqual(extracted[0]["source_engine"], "Financial Analysis")
        self.assertTrue(len(extracted[0]["calculation_records"]) > 0)
        self.assertEqual(extracted[0]["calculation_records"][0]["result_value"], 7.79)

    def test_04_extract_from_comparison_result(self):
        """Scenario 4: Extracts multi-company provenance records."""
        comparison_res = {
            "status": "success",
            "provenance": [
                {
                    "company": "Apple",
                    "financial_year": 2024,
                    "metric_name": "revenue",
                    "chunk_id": "chunk_apple_24"
                },
                {
                    "company": "Microsoft",
                    "financial_year": 2024,
                    "metric_name": "revenue",
                    "chunk_id": "chunk_msft_24"
                }
            ]
        }
        extracted = EvidenceService.extract_from_comparison_result(comparison_res)
        self.assertEqual(len(extracted), 2)
        self.assertEqual(extracted[0]["company"], "Apple")
        self.assertEqual(extracted[1]["company"], "Microsoft")
        self.assertEqual(extracted[0]["source_engine"], "Company Comparison")

    def test_05_extract_from_intelligence_and_risk(self):
        """Scenario 5: Extracts provenance records from Stage 7 and Stage 8 results."""
        intel_res = {
            "trend_results": {
                "Apple": {
                    "revenue": {
                        "provenance": [
                            {"company": "Apple", "financial_year": 2023, "metric_name": "revenue", "chunk_id": "c_23"}
                        ],
                        "calculation_records": [{"formula": "cagr_calc", "result_value": 2.36}]
                    }
                }
            }
        }
        extracted_intel = EvidenceService.extract_from_intelligence_result(intel_res)
        self.assertEqual(len(extracted_intel), 1)
        self.assertEqual(extracted_intel[0]["source_engine"], "Risk & Trends (Intelligence)")

        risk_res = {
            "company_profiles": {
                "Apple": {
                    "active_signals": [
                        {
                            "signal_type": "revenue_contraction",
                            "provenance": [{"company": "Apple", "financial_year": 2023, "metric_name": "revenue", "chunk_id": "c_risk"}],
                            "calculation_records": []
                        }
                    ]
                }
            }
        }
        extracted_risk = EvidenceService.extract_from_risk_result(risk_res)
        self.assertEqual(len(extracted_risk), 1)
        self.assertEqual(extracted_risk[0]["source_engine"], "Risk & Trends (Risk)")

    def test_06_direct_corpus_inventory_and_chunks(self):
        """Scenario 6: Loads direct corpus chunks for target enterprise."""
        apple_items = EvidenceService.get_corpus_evidence(company="Apple", year=2024)
        self.assertTrue(len(apple_items) > 0)
        first = apple_items[0]
        self.assertIn("company", first)
        self.assertEqual(first["company"], "Apple")
        self.assertIn("chunk_id", first)

    def test_07_evidence_card_html_blocks(self):
        """Scenario 7: Validates that 5-block evidence card renders without missing sections."""
        item = {
            "company": "Apple",
            "financial_year": 2024,
            "document_year": 2024,
            "metric": "revenue",
            "raw_token": "$ 383,285",
            "raw_value": 383285.0,
            "unit": "million",
            "normalized_usd": 383285000000.0,
            "source_file": "Apple_2024_10k.pdf",
            "section": "Item 8",
            "pages": [45],
            "chunk_id": "chunk_apple_ops",
            "text": "Total net sales were $383,285 million.",
            "calculation_records": [{"formula": "A + B", "result_value": 100, "result_unit": "$"}],
            "rank": 1,
            "rerank_score": 0.95
        }
        html = EvidenceFormatter.render_evidence_card_html(item, index=1)
        self.assertIn("EVIDENCE RECORD #1", html)
        self.assertIn("Source Metadata", html)
        self.assertIn("Apple", html)
        self.assertIn("FY2024", html)
        self.assertIn("chunk_apple_ops", html)
        self.assertIn("Financial Values & Metric", html)
        self.assertIn("$ 383,285", html)
        self.assertIn("Verbatim SEC Disclosure Snippet", html)
        self.assertIn("Total net sales were $383,285 million.", html)
        self.assertIn("Calculation Lineage", html)
        self.assertIn("Formula: A + B", html)
        self.assertIn("Retrieval & Telemetry", html)
        self.assertIn("Rank: <b>#1</b>", html)

    def test_08_evidence_overview_table_schema(self):
        """Scenario 8: Verifies columns and data types of high-density overview table."""
        items = [
            {
                "company": "Apple",
                "financial_year": 2024,
                "section": "Item 8",
                "pages": [45],
                "metric": "revenue",
                "raw_token": "$ 383,285",
                "raw_value": 383285.0,
                "unit": "million",
                "normalized_usd": 383285000000.0,
                "chunk_id": "cid_1",
                "source_file": "apple_10k.pdf"
            }
        ]
        df = EvidenceFormatter.format_evidence_overview_table(items)
        self.assertIsInstance(df, pd.DataFrame)
        expected_cols = [
            "Company", "Financial Year", "Section", "Page",
            "Metric", "Raw Token", "Raw Value", "Unit",
            "Normalized USD", "Chunk ID", "Source File"
        ]
        for col in expected_cols:
            self.assertIn(col, df.columns)
        self.assertEqual(len(df), 1)

    def test_09_all_six_sidebar_routes_registration(self):
        """Scenario 9: Confirms all 6 sidebar routes are registered without dead ends."""
        expected_routes = [
            "DASHBOARD", "ASK_DOCUMENTS", "FINANCIAL_ANALYSIS",
            "COMPANY_COMPARISON", "RISK_TRENDS", "EVIDENCE_SOURCES"
        ]
        for route_key in expected_routes:
            self.assertIn(route_key, PAGES)
            route_name = PAGES[route_key]
            self.assertTrue(len(route_name) > 0)
            self.assertIn(route_name, PAGE_ICONS)

    def test_10_app_state_session_persistence(self):
        """Scenario 10: Tests session state wrapper accessors and mutators."""
        AppState.init()
        AppState.set_selected_company("Microsoft")
        self.assertEqual(AppState.get_selected_company(), "Microsoft")

        AppState.set_selected_year(2024)
        self.assertEqual(AppState.get_selected_year(), 2024)

        AppState.set_current_page("Evidence & Sources")
        self.assertEqual(AppState.get_current_page(), "Evidence & Sources")

    def test_11_empty_and_error_states_resilience(self):
        """Scenario 11: Confirms fallback to 'Not available' on empty or missing fields."""
        empty_rec = EvidenceService.normalize_record({}, source_engine="Empty Source")
        self.assertEqual(empty_rec["company"], "Unknown")
        self.assertEqual(empty_rec["financial_year"], "Not available")
        self.assertEqual(empty_rec["source_file"], "Not available")

        # HTML formatting of empty item
        html = EvidenceFormatter.render_evidence_card_html(empty_rec, index=1)
        self.assertIn("Not available", html)

        # Empty table
        empty_df = EvidenceFormatter.format_evidence_overview_table([])
        self.assertIsInstance(empty_df, pd.DataFrame)
        self.assertEqual(len(empty_df), 0)

    def test_12_page_renderers_callable(self):
        """Scenario 12: Confirms all 6 page rendering entry points are valid callable functions."""
        renderers = [
            render_dashboard,
            render_ask_documents,
            render_financial_analysis,
            render_company_comparison,
            render_risk_trends,
            render_evidence_sources
        ]
        for fn in renderers:
            self.assertTrue(callable(fn))


if __name__ == "__main__":
    unittest.main()
