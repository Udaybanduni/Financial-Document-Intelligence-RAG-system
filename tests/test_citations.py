"""
Unit Tests for Stage 5 Phase 6: Citation & Source Provenance
"""

import os
import sys
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from rag.query_processor import ParsedQuery
from rag.metadata_filter import RetrievalFilters
from rag.evidence import EvidencePackBuilder
from rag.citations import CitationResolver, Citation


class TestCitations(unittest.TestCase):
    """Test suite for Citation resolution and provenance metadata guarantees."""

    def setUp(self):
        self.pq = ParsedQuery(raw_query="Apple net sales", company="Apple", financial_year=2023)
        self.raw_cands = [
            {
                "chunk_id": "apple_2023_p23_c061",
                "company": "Apple",
                "document_year": 2023,
                "financial_year": 2023,
                "section_header": "Item 7. MD&A",
                "source_pages": [23],
                "source_file": "AAPL_2023.pdf",
                "text": "Total net sales were $383,285 million in 2023."
            },
            {
                "chunk_id": "apple_2024_p51_c123",
                "company": "Apple",
                "document_year": 2024,
                "financial_year": 2024,
                "section_header": "Note 13. Segments",
                "source_pages": [51],
                "source_file": "AAPL_2024.pdf",
                "text": "Services net sales were $85,200 million."
            }
        ]
        self.pack = EvidencePackBuilder.build(
            query=self.pq.raw_query,
            parsed_query=self.pq,
            filters=RetrievalFilters(),
            raw_candidates=self.raw_cands
        )

    def test_01_single_citation_resolution(self):
        answer = "Apple's 2023 net sales were $383,285 million [Evidence 1]."
        clean_ans, citations = CitationResolver.resolve_citations(answer, self.pack)

        self.assertEqual(len(citations), 1)
        c = citations[0]
        self.assertEqual(c.evidence_index, 1)
        self.assertEqual(c.company, "Apple")
        self.assertEqual(c.document_year, 2023)
        self.assertEqual(c.pages, [23])
        self.assertEqual(c.section, "Item 7. MD&A")
        self.assertEqual(c.chunk_id, "apple_2023_p23_c061")
        self.assertEqual(c.formatted_citation, "[Apple, 2023 Form 10-K, p. 23, Section: Item 7. MD&A]")

    def test_02_multiple_citations_resolution(self):
        answer = "Net sales were $383,285M [Evidence 1], while Services reached $85,200M [Evidence 2]."
        clean_ans, citations = CitationResolver.resolve_citations(answer, self.pack)

        self.assertEqual(len(citations), 2)
        self.assertEqual(citations[0].evidence_index, 1)
        self.assertEqual(citations[1].evidence_index, 2)
        self.assertEqual(citations[1].chunk_id, "apple_2024_p51_c123")
        self.assertEqual(citations[1].section, "Note 13. Segments")

    def test_03_zero_citations_on_abstention(self):
        answer = "I couldn't find sufficient evidence in the indexed documents to answer this reliably."
        clean_ans, citations = CitationResolver.resolve_citations(answer, self.pack)
        self.assertEqual(len(citations), 0)


if __name__ == "__main__":
    unittest.main()
