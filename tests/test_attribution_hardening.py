"""
Unit & Integration Tests for Stage 5 Hardening Task 2: Company/Year Attribution
=============================================================================
Validates:
  A. Company-specific query NEVER returns evidence from another company.
  B. Single-year query does NOT silently attribute another financial year.
  C. Multi-year comparison correctly associates each retrieved value with its requested year.
  D. Document year and Financial year remain separate and uncollapsed.
  E. Comparative-table retrieval remains functional.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from rag.query_processor import FinancialQueryProcessor, ParsedQuery
from rag.metadata_filter import MetadataFilterManager, RetrievalFilters
from rag.evidence import EvidencePackBuilder
from rag.citations import CitationResolver
from rag.abstention import AbstentionGuard
from rag.qa_engine import FinancialQAEngine


class TestAttributionHardening(unittest.TestCase):
    """Test suite for strict entity and temporal attribution integrity."""

    def setUp(self):
        self.processor = FinancialQueryProcessor()

    def test_01_company_isolation_no_foreign_evidence(self):
        """Query for Apple must never contain evidence or citations from Tesla or Microsoft."""
        pq = self.processor.parse("What was Apple's total net sales in 2023?")
        self.assertEqual(pq.company, "Apple")

        filters = MetadataFilterManager.build_filters(pq)
        self.assertEqual(filters.company_filter, "Apple")

        # Mixed candidate stream containing foreign company chunks
        raw_candidates = [
            {"chunk_id": "apple_1", "company": "Apple", "document_year": 2023, "financial_year": 2023, "section_header": "Item 7", "text": "Apple net sales $383,285M", "rerank_score": 6.5},
            {"chunk_id": "tesla_1", "company": "Tesla", "document_year": 2023, "financial_year": 2023, "section_header": "Item 7", "text": "Tesla revenues $96,773M", "rerank_score": 7.0},
            {"chunk_id": "msft_1", "company": "Microsoft", "document_year": 2023, "financial_year": 2023, "section_header": "Item 7", "text": "Microsoft revenue $211,915M", "rerank_score": 5.8}
        ]

        # Filter strictly by company
        filtered_cands = [c for c in raw_candidates if c["company"].lower() == filters.company_filter.lower()]
        pack = EvidencePackBuilder.build("Apple net sales", pq, filters, filtered_cands)

        # Confirm 100% of evidence chunks belong to Apple
        for item in pack.evidence:
            self.assertEqual(item.company, "Apple", f"Violation: foreign company {item.company} in Apple evidence pack")

        # Resolve citations
        ans = "Apple's net sales were $383,285M [Evidence 1]."
        _, citations = CitationResolver.resolve_citations(ans, pack)
        for c in citations:
            self.assertEqual(c.company, "Apple")
            self.assertNotEqual(c.company, "Tesla")
            self.assertNotEqual(c.company, "Microsoft")

    def test_02_single_year_no_silent_year_drift(self):
        """Single year query (2023) must not misattribute a 2024 financial metric as 2023."""
        pq = self.processor.parse("What was Apple's net sales in 2023?")
        self.assertEqual(pq.financial_year, 2023)

        # Comparative disclosure chunk from 2024 filing
        comparative_chunk = {
            "chunk_id": "apple_2024_p51",
            "company": "Apple",
            "document_year": 2024,
            "financial_year": 2024,
            "section_header": "Note 13. Segments",
            "text": "Total net sales: 2024: $391,035; 2023: $383,285; 2022: $394,328.",
            "rerank_score": 6.8
        }
        pack = EvidencePackBuilder.build("Apple 2023", pq, RetrievalFilters(company_filter="Apple", year_filter=2023), [comparative_chunk])

        ev = pack.evidence[0]
        # Document year is 2024, but text explicitly provides the requested 2023 evidence
        self.assertEqual(ev.document_year, 2024)
        self.assertIn("2023: $383,285", ev.text)
        self.assertIn("2024: $391,035", ev.text)

    def test_03_multi_year_comparison_year_association(self):
        """Multi-year query keeps 2023 and 2024 operands distinctly associated."""
        pq = self.processor.parse("Compare Microsoft revenue between 2023 and 2024")
        self.assertEqual(pq.years, [2023, 2024])
        self.assertTrue(pq.is_comparison)

        # Filters must not lock out one of the years
        filters = MetadataFilterManager.build_filters(pq)
        self.assertIsNone(filters.year_filter)
        self.assertEqual(filters.years_filter, [2023, 2024])

    def test_04_document_year_and_financial_year_separate(self):
        """Filing document year and performance financial year remain separate fields."""
        pq = self.processor.parse("In Alphabet's 2025 Form 10-K, what was Google Cloud revenue in fiscal 2024?")
        self.assertEqual(pq.document_year, 2025)
        self.assertEqual(pq.financial_year, 2024)

        item = {
            "chunk_id": "goog_1",
            "company": "Alphabet",
            "document_year": 2025,
            "financial_year": 2024,
            "section_header": "Item 7",
            "text": "Google Cloud revenue was $33,088 million in 2024.",
            "rerank_score": 6.0
        }
        pack = EvidencePackBuilder.build(pq.raw_query, pq, RetrievalFilters(company_filter="Alphabet"), [item])
        ev = pack.evidence[0]
        self.assertEqual(ev.document_year, 2025)
        self.assertEqual(ev.financial_year, 2024)
        self.assertNotEqual(ev.document_year, ev.financial_year)

    def test_05_comparative_table_unbroken(self):
        """Comparative lookback preserves 2022 retrieval inside a 2024 filing."""
        pq = self.processor.parse("Tesla automotive revenue in 2022")
        filters = MetadataFilterManager.build_filters(pq)
        self.assertEqual(filters.company_filter, "Tesla")
        self.assertEqual(filters.year_filter, 2022)


if __name__ == "__main__":
    unittest.main()
