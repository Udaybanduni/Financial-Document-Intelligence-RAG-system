"""
Unit Tests for Stage 5 Phase 4: Structured EvidencePack
"""

import os
import sys
import json
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from rag.query_processor import ParsedQuery
from rag.metadata_filter import RetrievalFilters
from rag.evidence import EvidencePack, EvidenceItem, EvidencePackBuilder


class TestEvidencePack(unittest.TestCase):
    """Test suite verifying EvidencePack construction and serialization without an LLM."""

    def setUp(self):
        self.pq = ParsedQuery(
            raw_query="What was Apple's total net sales in 2023?",
            company="Apple",
            financial_year=2023,
            metric="net sales"
        )
        self.filters = RetrievalFilters(company_filter="Apple", year_filter=2023)
        self.raw_cands = [
            {
                "chunk_id": "apple_2023_p23_c061",
                "company": "Apple",
                "document_year": 2023,
                "financial_year": 2023,
                "section_header": "Item 7. MD&A",
                "source_pages": [23],
                "source_file": "AAPL_2023.pdf",
                "text": "Total net sales were $383,285 million in 2023.",
                "dense_score": 0.82,
                "bm25_score": 14.5,
                "rrf_score": 0.016,
                "rerank_score": 6.85
            }
        ]

    def test_01_build_and_fields(self):
        pack = EvidencePackBuilder.build(
            query=self.pq.raw_query,
            parsed_query=self.pq,
            filters=self.filters,
            raw_candidates=self.raw_cands
        )
        self.assertTrue(pack.has_evidence)
        self.assertEqual(pack.evidence_count, 1)
        self.assertEqual(pack.max_rerank_score, 6.85)

        item = pack.evidence[0]
        self.assertEqual(item.chunk_id, "apple_2023_p23_c061")
        self.assertEqual(item.company, "Apple")
        self.assertEqual(item.financial_year, 2023)
        self.assertEqual(item.pages, [23])
        self.assertIn("$383,285 million", item.text)

    def test_02_json_serializability(self):
        pack = EvidencePackBuilder.build(
            query=self.pq.raw_query,
            parsed_query=self.pq,
            filters=self.filters,
            raw_candidates=self.raw_cands
        )
        json_str = pack.to_json()
        d = json.loads(json_str)
        self.assertEqual(d["query"], self.pq.raw_query)
        self.assertEqual(d["filters"]["company_filter"], "Apple")
        self.assertEqual(len(d["evidence"]), 1)

    def test_03_format_context_for_prompt(self):
        pack = EvidencePackBuilder.build(
            query=self.pq.raw_query,
            parsed_query=self.pq,
            filters=self.filters,
            raw_candidates=self.raw_cands
        )
        context = pack.format_context_for_prompt()
        self.assertIn("[Evidence 1]", context)
        self.assertIn("Company: Apple", context)
        self.assertIn("Financial Year: 2023", context)
        self.assertIn("Page(s): 23", context)
        self.assertIn("Total net sales were $383,285 million", context)

    def test_04_empty_candidates_handling(self):
        pack = EvidencePackBuilder.build(
            query="Unknown company",
            parsed_query=ParsedQuery(raw_query="Unknown"),
            filters=RetrievalFilters(),
            raw_candidates=[]
        )
        self.assertFalse(pack.has_evidence)
        self.assertEqual(pack.evidence_count, 0)
        self.assertIsNone(pack.max_rerank_score)
        context = pack.format_context_for_prompt()
        self.assertIn("NO EVIDENCE AVAILABLE", context)


if __name__ == "__main__":
    unittest.main()
