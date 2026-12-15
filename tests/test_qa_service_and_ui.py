"""
Unit Tests for Stage 10: Ask Documents (QA Service & UI Formatters - Phase 2)
=============================================================================
Validates:
  1. Successful QA request handling
  2. Company-specific request filtering
  3. Year-specific request filtering
  4. Citation rendering & DataFrame structure
  5. Evidence rendering & metadata badges
  6. Insufficient evidence / safe abstention box rendering
  7. Ambiguous evidence handling & alert rendering
  8. Empty query input validation
  9. Backend failure resilience & error formatting
 10. Response formatting & status badges
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd

# Add repo root and src/
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
for p in [_repo_root, _src_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from app.services.qa_service import QAService
    from app.formatters.citations import CitationFormatter
    from app.formatters.responses import ResponseFormatter
    from rag.qa_engine import FinancialQAResponse, FinancialQAEngine
except ImportError:
    from src.app.services.qa_service import QAService
    from src.app.formatters.citations import CitationFormatter
    from src.app.formatters.responses import ResponseFormatter
    from src.rag.qa_engine import FinancialQAResponse, FinancialQAEngine


class TestQAServiceAndUIPhase2(unittest.TestCase):
    """Phase 2 QA Service and Formatter test suite."""

    def setUp(self):
        self.mock_engine = MagicMock(spec=FinancialQAEngine)
        self.service = QAService(qa_engine=self.mock_engine)

    def test_1_successful_qa_request(self):
        """Scenario 1: Verifies successful QA request execution and response mapping."""
        mock_response = FinancialQAResponse(
            query="What was Apple's total revenue in 2023?",
            answer="In fiscal year 2023, Apple Inc. reported total net sales of $383,285 million.",
            filters_applied={"company": "Apple", "years": [2023]},
            evidence=[
                {
                    "company": "Apple",
                    "financial_year": 2023,
                    "document_year": 2023,
                    "section": "Item 8 - Financial Statements",
                    "pages": [38],
                    "chunk_id": "apple_2023_p38_c088",
                    "source_file": "AAPL_2023_10K.pdf",
                    "rerank_score": 5.42,
                    "text": "Total net sales were $383,285 million in 2023 compared to $394,328 million in 2022."
                }
            ],
            citations=[
                {
                    "company": "Apple",
                    "financial_year": 2023,
                    "document_year": 2023,
                    "section": "Item 8 - Financial Statements",
                    "pages": [38],
                    "chunk_id": "apple_2023_p38_c088",
                    "source_file": "AAPL_2023_10K.pdf"
                }
            ],
            abstained=False,
            abstention_reason=None,
            retrieval_metadata={"dense_hits": 10, "sparse_hits": 10, "reranked_hits": 5}
        )
        self.mock_engine.answer_query.return_value = mock_response

        result = self.service.query("What was Apple's total revenue in 2023?")

        self.assertFalse(result["abstained"])
        self.assertIn("Apple Inc. reported total net sales", result["answer"])
        self.assertEqual(len(result["evidence"]), 1)
        self.assertEqual(len(result["citations"]), 1)
        self.assertEqual(result["citations"][0]["chunk_id"], "apple_2023_p38_c088")
        self.mock_engine.answer_query.assert_called_once_with("What was Apple's total revenue in 2023?")

    def test_2_company_specific_request(self):
        """Scenario 2: Verifies that company filter is correctly prepended to query text if missing."""
        mock_response = FinancialQAResponse(
            query="Microsoft: What was cloud revenue?",
            answer="Microsoft Cloud revenue was $111.6 billion.",
            filters_applied={"company": "Microsoft"},
            evidence=[],
            citations=[],
            abstained=False
        )
        self.mock_engine.answer_query.return_value = mock_response

        # Pass company filter 'Microsoft' when query does not mention Microsoft
        result = self.service.query("What was cloud revenue?", company_filter="Microsoft")

        self.mock_engine.answer_query.assert_called_once_with("Microsoft: What was cloud revenue?")
        self.assertEqual(result["effective_query"], "Microsoft: What was cloud revenue?")

    def test_3_year_specific_request(self):
        """Scenario 3: Verifies that year filter is correctly appended to query text if missing."""
        mock_response = FinancialQAResponse(
            query="Apple revenue in 2024",
            answer="Apple's total net sales in 2024 were $391,035 million.",
            filters_applied={"company": "Apple", "years": [2024]},
            evidence=[],
            citations=[],
            abstained=False
        )
        self.mock_engine.answer_query.return_value = mock_response

        result = self.service.query("Apple revenue", year_filter=2024)

        self.mock_engine.answer_query.assert_called_once_with("Apple revenue in 2024")
        self.assertEqual(result["effective_query"], "Apple revenue in 2024")

    def test_4_citation_rendering(self):
        """Scenario 4: Verifies citation string formatting and DataFrame transformation."""
        citations = [
            {
                "company": "Apple",
                "financial_year": 2023,
                "document_year": 2023,
                "section": "Item 8",
                "pages": [38],
                "chunk_id": "apple_2023_p38_c088",
                "source_file": "AAPL_2023_10K.pdf"
            },
            {
                "company": "Microsoft",
                "financial_year": 2024,
                "document_year": 2024,
                "section": "Item 7",
                "pages": [42, 43],
                "chunk_id": "msft_2024_p42_c015",
                "source_file": "MSFT_2024_10K.pdf"
            }
        ]

        # 1. Single citation string badge
        tag = CitationFormatter.format_citation_string(citations[0])
        self.assertEqual(tag, "[Apple | FY2023 | Item 8 | Page 38 | Chunk: apple_2023_p38_c088]")

        # 2. DataFrame conversion for table rendering
        df: pd.DataFrame = CitationFormatter.citations_to_dataframe(citations)
        self.assertEqual(len(df), 2)
        self.assertListEqual(
            list(df.columns),
            ["#", "Company", "Financial Year", "Document Year", "Section", "Page(s)", "Chunk ID", "Source Document"]
        )
        self.assertEqual(df.iloc[0]["Company"], "Apple")
        self.assertEqual(df.iloc[1]["Page(s)"], "42, 43")

    def test_5_evidence_rendering(self):
        """Scenario 5: Verifies evidence chunk markdown card formatting with metadata badges."""
        item = {
            "company": "Amazon",
            "financial_year": 2023,
            "document_year": 2023,
            "section": "Item 8 - Note 1",
            "pages": [65],
            "chunk_id": "amzn_2023_p65_c102",
            "source_file": "AMZN_2023_10K.pdf",
            "rerank_score": 4.882,
            "text": "Net income was $30.4 billion in 2023."
        }

        md = CitationFormatter.render_evidence_markdown(item, index=2)

        self.assertIn("**Evidence #2**", md)
        self.assertIn("`Amazon` (FY2023 / Doc 2023)", md)
        self.assertIn("`Item 8 - Note 1`", md)
        self.assertIn("Page**: `65`", md)
        self.assertIn("`amzn_2023_p65_c102`", md)
        self.assertIn("Rerank Score: `4.882`", md)
        self.assertIn("> Net income was $30.4 billion in 2023.", md)

    def test_6_insufficient_evidence_abstention(self):
        """Scenario 6: Verifies safe abstention handling and rendering when evidence is insufficient."""
        mock_response = FinancialQAResponse(
            query="What was Netflix subscriber growth in 2023?",
            answer="The requested information could not be verified from the available financial documents. No unsupported answer was generated.",
            filters_applied={},
            evidence=[],
            citations=[],
            abstained=True,
            abstention_reason="Company 'Netflix' is not in the indexed SEC Form 10-K corpus (covers 11 companies)."
        )
        self.mock_engine.answer_query.return_value = mock_response

        result = self.service.query("What was Netflix subscriber growth in 2023?")

        self.assertTrue(result["abstained"])
        self.assertEqual(result["abstention_reason"], "Company 'Netflix' is not in the indexed SEC Form 10-K corpus (covers 11 companies).")

        # HTML box rendering
        box_html = ResponseFormatter.render_abstention_box(result["abstention_reason"])
        self.assertIn("⚠️ Insufficient Evidence", box_html)
        self.assertIn("No unsupported answer was generated", box_html)
        self.assertIn("Netflix", box_html)

    def test_7_ambiguous_evidence(self):
        """Scenario 7: Verifies ambiguous evidence rendering and structured handling."""
        mock_response = FinancialQAResponse(
            query="What was the operating profit?",
            answer="Multiple conflicting evidence candidates were found.",
            filters_applied={},
            evidence=[],
            citations=[],
            abstained=True,
            abstention_reason="Ambiguous evidence candidates found across multiple entities."
        )
        self.mock_engine.answer_query.return_value = mock_response

        result = self.service.query("What was the operating profit?")

        self.assertTrue(result["abstained"])
        self.assertIn("Ambiguous evidence", result["abstention_reason"])

        # Ambiguity alert box rendering
        box_html = ResponseFormatter.render_ambiguity_box("Multiple entity candidates found.")
        self.assertIn("⚠️ Ambiguous Evidence", box_html)
        self.assertIn("The system did not select an unsupported value.", box_html)
        self.assertIn("Multiple entity candidates found.", box_html)

    def test_8_empty_query(self):
        """Scenario 8: Verifies empty and whitespace queries are rejected safely without backend errors."""
        result_empty = self.service.query("")
        self.assertTrue(result_empty["abstained"])
        self.assertEqual(result_empty["abstention_reason"], "Empty question entered.")
        self.assertEqual(result_empty["answer"], "Please enter a valid financial question.")

        result_spaces = self.service.query("    \t\n  ")
        self.assertTrue(result_spaces["abstained"])
        self.assertEqual(result_spaces["abstention_reason"], "Empty question entered.")

        # Engine should NOT have been invoked
        self.mock_engine.answer_query.assert_not_called()

    def test_9_backend_failure_resilience(self):
        """Scenario 9: Verifies that unexpected backend exceptions are caught and wrapped safely."""
        self.mock_engine.answer_query.side_effect = RuntimeError("FAISS index memory read error")

        result = self.service.query("What was Apple's 2023 revenue?")

        self.assertTrue(result["abstained"])
        self.assertIn("FAISS index memory read error", result["abstention_reason"])
        self.assertIn("System encountered an error processing query", result["answer"])
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["citations"], [])

    def test_10_response_formatting_and_status_badges(self):
        """Scenario 10: Verifies status badge resolution across all system outcomes."""
        self.assertEqual(ResponseFormatter.get_status_badge("success"), "🟢 GROUNDED")
        self.assertEqual(ResponseFormatter.get_status_badge("grounded"), "🟢 GROUNDED")
        self.assertEqual(ResponseFormatter.get_status_badge("abstain"), "🟡 INSUFFICIENT EVIDENCE (ABSTAINED)")
        self.assertEqual(ResponseFormatter.get_status_badge("insufficient_evidence"), "🟡 INSUFFICIENT EVIDENCE (ABSTAINED)")
        self.assertEqual(ResponseFormatter.get_status_badge("ambiguous"), "🟠 AMBIGUOUS EVIDENCE")
        self.assertEqual(ResponseFormatter.get_status_badge("refusal"), "🔴 REFUSAL")
        self.assertEqual(ResponseFormatter.get_status_badge("custom_status"), "⚪ CUSTOM_STATUS")


class TestQAServiceLiveIntegration(unittest.TestCase):
    """End-to-end integration tests using real FinancialQAEngine with vector store and BM25."""

    @classmethod
    def setUpClass(cls):
        # Instantiate real service with actual cached engine
        from app.services.qa_service import QAService, get_cached_qa_engine
        cls.service = QAService(qa_engine=get_cached_qa_engine())

    def test_live_apple_revenue_query(self):
        """Tests real Stage 5 QA answering on Apple revenue query."""
        resp = self.service.query("What was Apple's total revenue in 2023?")
        self.assertFalse(resp["abstained"])
        self.assertTrue(len(resp["evidence"]) > 0)
        self.assertTrue(len(resp["citations"]) > 0)
        # Check Apple metadata
        cit = resp["citations"][0]
        self.assertEqual(cit["company"], "Apple")
        self.assertTrue(len(resp["answer"]) > 0)
        self.assertTrue(any("revenue" in e.get("text", "").lower() or "sales" in e.get("text", "").lower() for e in resp["evidence"]))

    def test_live_out_of_scope_abstention(self):
        """Tests real Stage 5 safe abstention on company not in 11-company corpus."""
        resp = self.service.query("What was Netflix streaming revenue in 2023?")
        self.assertTrue(resp["abstained"])
        self.assertIn("Netflix", resp["abstention_reason"])
        self.assertIn("not in the indexed SEC Form 10-K corpus", resp["abstention_reason"])


if __name__ == "__main__":
    unittest.main()

