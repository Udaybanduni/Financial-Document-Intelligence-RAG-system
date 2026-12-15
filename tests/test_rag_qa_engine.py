"""
Comprehensive Unit Tests for Stage 5 Financial QA / RAG Engine
==============================================================
Validates:
  1. Query parsing
  2. Company detection
  3. Year detection
  4. Financial-year vs document-year handling
  5. Metadata filtering
  6. EvidencePack construction
  7. Source traceability
  8. Citation generation
  9. No-evidence handling (abstention)
  10. Cross-company prevention
  11. Cross-year comparison
  12. Numerical preservation
  13. Calculation correctness
  14. LLM grounding behavior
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
from rag.retriever import FinancialRAGRetriever, RAGRetrieverConfig
from rag.evidence import EvidencePackBuilder, EvidencePack
from rag.citations import CitationResolver
from rag.abstention import AbstentionGuard, STANDARD_ABSTENTION_MESSAGE
from rag.calculator import FinancialCalculator
from rag.llm_client import MockLLMClient, HeuristicExtractorClient
from rag.qa_engine import FinancialQAEngine, FinancialQAResponse


class TestFinancialQAEngine(unittest.TestCase):
    """Stage 5 QA Engine Integration & Regression Test Suite."""

    def setUp(self):
        self.processor = FinancialQueryProcessor()
        self.mock_retriever = MagicMock()
        self.mock_llm = MockLLMClient()
        self.guard = AbstentionGuard(min_rerank_score=-4.0)

        self.engine = FinancialQAEngine(
            retriever=self.mock_retriever,
            llm_client=self.mock_llm,
            query_processor=self.processor,
            abstention_guard=self.guard
        )

    def test_01_query_parsing(self):
        parsed = self.processor.parse("What was Apple's total net sales in 2023?")
        self.assertEqual(parsed.company, "Apple")
        self.assertEqual(parsed.financial_year, 2023)
        self.assertEqual(parsed.metric, "net sales")
        self.assertFalse(parsed.is_comparison)

    def test_02_company_detection_all_11(self):
        test_cases = [
            ("Apple Inc net sales", "Apple"),
            ("Microsoft Azure growth", "Microsoft"),
            ("Amazon AWS net sales", "Amazon"),
            ("NVIDIA Data Center", "Nvidia"),
            ("Tesla gigafactory risks", "Tesla"),
            ("Alphabet Google Services", "Alphabet"),
            ("JPMorgan Chase net interest income", "jpMorgan"),
            ("Walmart eCommerce revenue", "Walmart"),
            ("Meta Family of Apps", "Meta"),
            ("Coca-Cola organic revenue", "CocaCola"),
            ("Berkshire Hathaway insurance earnings", "Berkshire")
        ]
        for query, expected_company in test_cases:
            parsed = self.processor.parse(query)
            self.assertEqual(parsed.company, expected_company, f"Failed on {query}")

    def test_03_year_detection_single_and_multi(self):
        p1 = self.processor.parse("Tesla automotive margin in 2024")
        self.assertEqual(p1.financial_year, 2024)
        self.assertEqual(p1.years, [2024])

        p2 = self.processor.parse("Compare Microsoft revenue between 2023 and 2024")
        self.assertEqual(p2.years, [2023, 2024])
        self.assertTrue(p2.is_comparison)

    def test_04_financial_vs_document_year_handling(self):
        p = self.processor.parse("In Alphabet's 2024 Form 10-K, what was Google Services revenue for fiscal 2023?")
        self.assertEqual(p.document_year, 2024)
        self.assertEqual(p.financial_year, 2023)
        self.assertIn(2023, p.years)

    def test_05_metadata_filtering(self):
        parsed = self.processor.parse("What was Apple's total net sales in 2023?")
        filters = MetadataFilterManager.build_filters(parsed)
        self.assertEqual(filters.company_filter, "Apple")
        self.assertEqual(filters.year_filter, 2023)
        self.assertFalse(filters.fallback_used)

    def test_06_evidence_pack_construction(self):
        parsed = self.processor.parse("Apple sales 2023")
        filters = RetrievalFilters(company_filter="Apple", year_filter=2023)
        raw_cands = [
            {
                "chunk_id": "apple_c01",
                "company": "Apple",
                "document_year": 2023,
                "financial_year": 2023,
                "section_header": "Item 7",
                "source_pages": [23],
                "text": "Total net sales were $383,285 million.",
                "rerank_score": 6.8
            }
        ]
        pack = EvidencePackBuilder.build("Apple sales 2023", parsed, filters, raw_cands)
        self.assertTrue(pack.has_evidence)
        self.assertEqual(pack.evidence_count, 1)
        self.assertEqual(pack.max_rerank_score, 6.8)

    def test_07_source_traceability(self):
        cands = [
            {
                "chunk_id": "apple_c01",
                "company": "Apple",
                "document_year": 2023,
                "financial_year": 2023,
                "section_header": "Note 13. Segments",
                "source_file": "AAPL_2023.pdf",
                "source_pages": [50, 51],
                "text": "Sales by segment.",
                "rerank_score": 5.4,
                "dense_score": 0.81,
                "bm25_score": 14.2,
                "rrf_score": 0.015
            }
        ]
        self.mock_retriever.retrieve.return_value = (cands, RetrievalFilters(company_filter="Apple"), self.processor.parse("Apple sales"))
        resp = self.engine.answer_query("Apple sales")
        self.assertFalse(resp.abstained)
        ev = resp.evidence[0]
        self.assertEqual(ev["source_file"], "AAPL_2023.pdf")
        self.assertEqual(ev["section"], "Note 13. Segments")
        self.assertEqual(ev["pages"], [50, 51])

    def test_08_citation_generation(self):
        answer = "Apple's net sales reached $383,285 million [Evidence 1]."
        item_cand = {
            "chunk_id": "apple_c01",
            "company": "Apple",
            "document_year": 2023,
            "financial_year": 2023,
            "section_header": "Item 7",
            "source_pages": [23],
            "text": "Net sales $383,285 million.",
            "rerank_score": 6.5
        }
        pack = EvidencePackBuilder.build("Apple query", self.processor.parse("Apple"), RetrievalFilters(), [item_cand])
        _, citations = CitationResolver.resolve_citations(answer, pack)
        self.assertEqual(len(citations), 1)
        self.assertEqual(citations[0].formatted_citation, "[Apple, 2023 Form 10-K, p. 23, Section: Item 7]")

    def test_09_no_evidence_handling_abstains(self):
        self.mock_retriever.retrieve.return_value = ([], RetrievalFilters(), self.processor.parse("Nonexistent metric"))
        resp = self.engine.answer_query("Nonexistent metric")
        self.assertTrue(resp.abstained)
        self.assertEqual(resp.answer, STANDARD_ABSTENTION_MESSAGE)
        self.assertEqual(len(resp.citations), 0)

    def test_10_cross_company_prevention_abstains(self):
        # Query requested Tesla, but retriever returned Apple chunks
        apple_cand = [{
            "chunk_id": "apple_c01",
            "company": "Apple",
            "document_year": 2023,
            "financial_year": 2023,
            "section_header": "Item 7",
            "text": "Apple text",
            "rerank_score": 4.5
        }]
        self.mock_retriever.retrieve.return_value = (apple_cand, RetrievalFilters(company_filter="Tesla"), self.processor.parse("Tesla battery risks"))
        resp = self.engine.answer_query("Tesla battery risks")
        self.assertTrue(resp.abstained)
        self.assertIn("does not contain disclosures for requested company 'Tesla'", resp.abstention_reason)

    def test_11_cross_year_comparison_flow(self):
        pq = self.processor.parse("Compare Amazon AWS sales in 2023 and 2024")
        self.assertTrue(pq.is_comparison)
        filters = MetadataFilterManager.build_filters(pq)
        # Year filter should not be locked to a single year
        self.assertIsNone(filters.year_filter)
        self.assertEqual(filters.years_filter, [2023, 2024])

    def test_12_numerical_preservation(self):
        text = "Net sales were $383,285 million, compared to $394,328 million."
        numbers = FinancialCalculator.extract_numbers_with_context(text)
        vals = [n[0] for n in numbers]
        self.assertIn(383285.0, vals)
        self.assertIn(394328.0, vals)

    def test_13_calculation_correctness(self):
        calc = FinancialCalculator.percentage_change(
            old_val=383285.0,
            new_val=391035.0,
            label_old="2023",
            label_new="2024"
        )
        self.assertEqual(calc.result_value, 2.02)
        self.assertIn("((391,035.00 - 383,285.00) / 383,285.00) * 100 = +2.02%", calc.formatted_explanation)

    def test_14_llm_grounding_behavior(self):
        # Test full engine run with mock LLM verifying exact response packaging
        cand = [{
            "chunk_id": "apple_c01",
            "company": "Apple",
            "document_year": 2023,
            "financial_year": 2023,
            "section_header": "Item 7. MD&A",
            "source_pages": [23],
            "text": "Total net sales were $383,285 million.",
            "rerank_score": 7.0
        }]
        self.mock_llm.register_response("apple", "Apple's net sales were $383,285 million [Evidence 1].")
        self.mock_retriever.retrieve.return_value = (cand, RetrievalFilters(company_filter="Apple", year_filter=2023), self.processor.parse("Apple net sales 2023"))

        resp = self.engine.answer_query("Apple net sales 2023")
        self.assertFalse(resp.abstained)
        self.assertIn("$383,285 million", resp.answer)
        self.assertEqual(len(resp.citations), 1)
        self.assertEqual(resp.citations[0]["company"], "Apple")
        self.assertEqual(resp.citations[0]["pages"], [23])


if __name__ == "__main__":
    unittest.main()
