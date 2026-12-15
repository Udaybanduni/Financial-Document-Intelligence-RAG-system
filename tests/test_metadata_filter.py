"""
Unit Tests for Stage 5 Phase 2: Metadata Filtering & Controlled Fallback
"""

import unittest
from src.rag.query_processor import ParsedQuery
from src.rag.metadata_filter import MetadataFilterManager, RetrievalFilters


class TestMetadataFiltering(unittest.TestCase):
    """Test suite for metadata filter construction, multi-year handling, and fallback."""

    def test_01_company_filtering_rules(self):
        pq = ParsedQuery(raw_query="Apple revenue 2023", company="Apple", financial_year=2023)
        filters = MetadataFilterManager.build_filters(pq)
        self.assertEqual(filters.company_filter, "Apple")
        self.assertEqual(filters.year_filter, 2023)
        self.assertFalse(filters.fallback_used)

    def test_02_no_filter_query(self):
        pq = ParsedQuery(raw_query="What is a 10-K filing?")
        filters = MetadataFilterManager.build_filters(pq)
        self.assertIsNone(filters.company_filter)
        self.assertIsNone(filters.year_filter)
        self.assertIsNone(filters.section_filter)
        self.assertEqual(filters.years_filter, [])

    def test_03_cross_year_comparison_unrestricted_year(self):
        pq = ParsedQuery(
            raw_query="Compare Microsoft revenue 2023 and 2024",
            company="Microsoft",
            years=[2023, 2024],
            is_comparison=True
        )
        filters = MetadataFilterManager.build_filters(pq)
        self.assertEqual(filters.company_filter, "Microsoft")
        # For comparison queries across multiple years, single year_filter must be None
        self.assertIsNone(filters.year_filter)
        self.assertEqual(filters.years_filter, [2023, 2024])

    def test_04_wrong_company_prevention_on_empty(self):
        """Even if 0 results match, company filter must NEVER be relaxed."""
        pq = ParsedQuery(raw_query="Tesla solar roof revenue 2020", company="Tesla", financial_year=2020)
        initial_filters = MetadataFilterManager.build_filters(pq)

        # Mock retrieval returning nothing for 2020, and returning other companies if company is removed
        def mock_retrieval(query, filter_company=None, filter_year=None, filter_section=None):
            if filter_company == "Tesla" and filter_year == 2020:
                return []
            if filter_company == "Tesla" and filter_year is None:
                return []
            if filter_company is None:
                return [{"chunk_id": "apple_1", "company": "Apple"}]
            return []

        results, final_filters = MetadataFilterManager.execute_with_fallback(
            retrieval_fn=mock_retrieval,
            query=pq.raw_query,
            initial_filters=initial_filters,
            min_results=1
        )
        # Should return empty list rather than Apple chunks
        self.assertEqual(len(results), 0)
        self.assertEqual(final_filters.company_filter, "Tesla")
        self.assertTrue(final_filters.fallback_used)
        self.assertIn("Relaxed year filter", final_filters.fallback_reason)

    def test_05_fallback_relax_section_then_year(self):
        """Section filter should be relaxed before year filter."""
        pq = ParsedQuery(
            raw_query="Amazon AWS sales in Note 99 2024",
            company="Amazon",
            financial_year=2024,
            section="Note 99"
        )
        initial_filters = MetadataFilterManager.build_filters(pq)

        def mock_retrieval(query, filter_company=None, filter_year=None, filter_section=None):
            if filter_section == "Note 99":
                return []  # Note 99 doesn't exist
            # With section relaxed, Amazon 2024 exists!
            if filter_company == "Amazon" and filter_year == 2024 and filter_section is None:
                return [{"chunk_id": "amzn_2024_1", "company": "Amazon", "financial_year": 2024}]
            return []

        results, final_filters = MetadataFilterManager.execute_with_fallback(
            retrieval_fn=mock_retrieval,
            query=pq.raw_query,
            initial_filters=initial_filters,
            min_results=1
        )
        self.assertEqual(len(results), 1)
        self.assertTrue(final_filters.fallback_used)
        self.assertIsNone(final_filters.section_filter)
        self.assertEqual(final_filters.year_filter, 2024)
        self.assertIn("Relaxed section filter", final_filters.fallback_reason)


if __name__ == "__main__":
    unittest.main()
