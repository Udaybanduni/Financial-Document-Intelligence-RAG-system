"""
Unit Tests for Stage 5 Phase 7: Abstention & Low-Evidence Guardrails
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
from rag.abstention import AbstentionGuard, STANDARD_ABSTENTION_MESSAGE


class TestAbstention(unittest.TestCase):
    """Test suite for safe abstention rules under insufficient or discordant evidence."""

    def setUp(self):
        self.guard = AbstentionGuard(min_rerank_score=-4.0)

    def test_01_abstain_on_zero_evidence(self):
        pack = EvidencePackBuilder.build(
            query="Random query",
            parsed_query=ParsedQuery(raw_query="Random query"),
            filters=RetrievalFilters(),
            raw_candidates=[]
        )
        decision = self.guard.check(pack)
        self.assertTrue(decision.should_abstain)
        self.assertEqual(decision.evidence_count, 0)
        self.assertIsNone(decision.max_relevance_score)
        self.assertEqual(decision.message, STANDARD_ABSTENTION_MESSAGE)

    def test_02_abstain_on_company_mismatch(self):
        pq = ParsedQuery(raw_query="Tesla revenue", company="Tesla")
        # Evidence only has Apple chunks
        pack = EvidencePackBuilder.build(
            query=pq.raw_query,
            parsed_query=pq,
            filters=RetrievalFilters(company_filter="Tesla"),
            raw_candidates=[
                {
                    "chunk_id": "apple_1",
                    "company": "Apple",
                    "document_year": 2023,
                    "section_header": "Item 7",
                    "text": "Apple revenue $383,285.",
                    "rerank_score": 5.0
                }
            ]
        )
        decision = self.guard.check(pack, parsed_query=pq)
        self.assertTrue(decision.should_abstain)
        self.assertIn("does not contain disclosures for requested company 'Tesla'", decision.reason)

    def test_03_abstain_on_score_degradation(self):
        pq = ParsedQuery(raw_query="Obscure financial ratio", company="Apple")
        pack = EvidencePackBuilder.build(
            query=pq.raw_query,
            parsed_query=pq,
            filters=RetrievalFilters(company_filter="Apple"),
            raw_candidates=[
                {
                    "chunk_id": "apple_1",
                    "company": "Apple",
                    "document_year": 2023,
                    "section_header": "Item 7",
                    "text": "Unrelated passage.",
                    "rerank_score": -6.5  # Below -4.0 threshold
                }
            ]
        )
        decision = self.guard.check(pack, parsed_query=pq)
        self.assertTrue(decision.should_abstain)
        self.assertIn("falls below reliability threshold", decision.reason)

    def test_04_pass_on_valid_evidence(self):
        pq = ParsedQuery(raw_query="Apple net sales 2023", company="Apple")
        pack = EvidencePackBuilder.build(
            query=pq.raw_query,
            parsed_query=pq,
            filters=RetrievalFilters(company_filter="Apple", year_filter=2023),
            raw_candidates=[
                {
                    "chunk_id": "apple_1",
                    "company": "Apple",
                    "document_year": 2023,
                    "section_header": "Item 7",
                    "text": "Net sales were $383,285 million.",
                    "rerank_score": 6.8
                }
            ]
        )
        decision = self.guard.check(pack, parsed_query=pq)
        self.assertFalse(decision.should_abstain)
        self.assertEqual(decision.evidence_count, 1)
        self.assertEqual(decision.max_relevance_score, 6.8)


if __name__ == "__main__":
    unittest.main()
