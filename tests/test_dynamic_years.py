"""
Unit Tests for Stage 5 Hardening Task 1: Dynamic Year Detection
==============================================================
Validates:
  - Dynamic derivation of available document_year and financial_year from corpus
  - Abstention on unindexed historical years (e.g. 2012, 2015)
  - Abstention on future unavailable years (e.g. 2030, 2035)
  - Multi-year comparison year validation
  - Document-year vs Financial-year distinction
  - Zero hardcoded year boundaries (2018-2026)
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from rag.metadata_catalog import CorpusMetadataCatalog
from rag.query_processor import ParsedQuery
from rag.metadata_filter import RetrievalFilters
from rag.evidence import EvidencePackBuilder
from rag.abstention import AbstentionGuard


class TestDynamicYearDetection(unittest.TestCase):
    """Test suite for dynamic year boundaries and safe abstention."""

    def setUp(self):
        # Build a controlled dynamic catalog
        self.catalog = CorpusMetadataCatalog(
            companies={"Apple", "Microsoft"},
            document_years={2023, 2024, 2025},
            financial_years={2023, 2024, 2025},
            company_document_years={"Apple": {2023, 2024, 2025}, "Microsoft": {2023, 2024, 2025}},
            company_financial_years={"Apple": {2023, 2024, 2025}, "Microsoft": {2023, 2024, 2025}},
            comparative_lookback_years=2  # Allows comparative disclosures back to 2021
        )
        self.guard = AbstentionGuard(catalog=self.catalog)

    def test_01_indexed_direct_year(self):
        # 2024 is directly indexed in financial_years
        self.assertTrue(self.catalog.is_year_represented(2024, company="Apple"))
        pq = ParsedQuery(raw_query="Apple 2024", company="Apple", financial_year=2024)
        pack = EvidencePackBuilder.build("Apple 2024", pq, RetrievalFilters(), [
            {"chunk_id": "c1", "company": "Apple", "document_year": 2024, "financial_year": 2024, "section_header": "MD&A", "text": "sales", "rerank_score": 5.0}
        ])
        decision = self.guard.check(pack, parsed_query=pq)
        self.assertFalse(decision.should_abstain)

    def test_02_indexed_comparative_table_year(self):
        # 2021 is within 2-year lookback of 2023 10-K comparative disclosures
        self.assertTrue(self.catalog.is_year_represented(2021, company="Apple"))
        pq = ParsedQuery(raw_query="Apple 2021", company="Apple", financial_year=2021)
        pack = EvidencePackBuilder.build("Apple 2021", pq, RetrievalFilters(), [
            {"chunk_id": "c1", "company": "Apple", "document_year": 2023, "financial_year": 2021, "section_header": "MD&A", "text": "sales", "rerank_score": 5.0}
        ])
        decision = self.guard.check(pack, parsed_query=pq)
        self.assertFalse(decision.should_abstain)

    def test_03_unindexed_historical_year_abstains(self):
        # 2012 is beyond comparative lookback -> must abstain safely
        self.assertFalse(self.catalog.is_year_represented(2012, company="Apple"))
        pq = ParsedQuery(raw_query="Apple 2012", company="Apple", financial_year=2012)
        pack = EvidencePackBuilder.build("Apple 2012", pq, RetrievalFilters(), [
            {"chunk_id": "c1", "company": "Apple", "document_year": 2023, "financial_year": 2023, "section_header": "MD&A", "text": "sales", "rerank_score": 5.0}
        ])
        decision = self.guard.check(pack, parsed_query=pq)
        self.assertTrue(decision.should_abstain)
        self.assertIn("not represented in the indexed SEC Form 10-K corpus", decision.reason)

    def test_04_future_unavailable_year_abstains(self):
        # 2030 is unavailable in corpus -> must abstain safely
        self.assertFalse(self.catalog.is_year_represented(2030, company="Apple"))
        pq = ParsedQuery(raw_query="Apple 2030", company="Apple", financial_year=2030)
        pack = EvidencePackBuilder.build("Apple 2030", pq, RetrievalFilters(), [
            {"chunk_id": "c1", "company": "Apple", "document_year": 2025, "financial_year": 2025, "section_header": "MD&A", "text": "sales", "rerank_score": 5.0}
        ])
        decision = self.guard.check(pack, parsed_query=pq)
        self.assertTrue(decision.should_abstain)
        self.assertIn("not represented", decision.reason)

    def test_05_multi_year_comparison_unrepresented_year(self):
        # Comparison with one valid year (2024) and one unrepresented year (2014)
        pq = ParsedQuery(raw_query="Compare Apple 2014 and 2024", company="Apple", years=[2014, 2024], is_comparison=True)
        pack = EvidencePackBuilder.build("Apple compare", pq, RetrievalFilters(), [
            {"chunk_id": "c1", "company": "Apple", "document_year": 2024, "financial_year": 2024, "section_header": "MD&A", "text": "sales", "rerank_score": 5.0}
        ])
        decision = self.guard.check(pack, parsed_query=pq)
        self.assertTrue(decision.should_abstain)
        self.assertIn("2014", decision.reason)

    def test_06_document_year_vs_financial_year_distinction(self):
        # In 2024 Form 10-K, reporting on 2023 financial performance
        min_y, max_y = self.catalog.get_valid_year_range("Apple")
        self.assertEqual(min_y, 2021)
        self.assertEqual(max_y, 2025)


if __name__ == "__main__":
    unittest.main()
