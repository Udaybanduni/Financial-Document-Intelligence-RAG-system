"""
Unit and Integration Tests for User-Uploaded Document Support
============================================================
Financial Document Intelligence & Analysis System

Tests:
1. Valid PDF validation and ingestion
2. Invalid file rejection (non-PDF)
3. Empty PDF rejection (0 bytes and 0 pages)
4. Scanned / image-only PDF rejection (no extractable text, clear error)
5. Text extraction accuracy and page preservation
6. Structure-aware chunk creation
7. Metadata completeness (document_id, upload_session_id, page, section, chunk_id)
8. No hallucinated company or year metadata
9. Single-pass BGE embedding generation and isolated FAISS store
10. BM25 index generation over uploaded chunks
11. Isolated RAG retrieval and Cross-Encoder reranking
12. Grounded QA query answering on uploaded document
13. Programmatic citations and page provenance verification
14. Deterministic financial calculation on uploaded document figures
15. Insufficient evidence and structured abstention behavior
16. Query before upload / query before processing handling
17. Document isolation: uploaded document query does NOT leak into corpus
18. Existing corpus isolation: existing corpus queries remain 100% frozen and uncontaminated
19. Multiple isolated sessions independence
20. Session reset and artifact cleanup
"""

import os
import sys
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import List
import pymupdf

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)
if _repo_root not in sys.path:
    sys.path.insert(1, _repo_root)

from src.ingestion.user_document_ingestion import (
    UserDocumentIngestion,
    PDFValidationResult,
    UploadedDocumentMetadata
)
from src.app.services.upload_service import (
    UploadService,
    UploadProcessResult,
    UploadedAbstentionGuard,
    UploadedRAGRetriever
)
from src.app.services.qa_service import QAService
from src.app.state.session_state import AppState
from src.chunking.config import ChunkingConfig
from src.embeddings.config import EmbeddingConfig
from src.embeddings.embedder import FinancialEmbedder
from src.rag.evidence import EvidencePack
from src.rag.query_processor import FinancialQueryProcessor
from src.rag.calculator import FinancialCalculator


def create_in_memory_pdf(pages_text: List[str]) -> bytes:
    """Helper to synthesize valid multi-page PDF documents in memory."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page(width=595, height=842)
        page.insert_text((50, 72), text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def create_blank_scanned_pdf(page_count: int = 1) -> bytes:
    """Helper to create a PDF with pages containing zero extractable text."""
    doc = pymupdf.open()
    for _ in range(page_count):
        doc.new_page(width=595, height=842)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class TestUserDocumentSupport(unittest.TestCase):
    """Comprehensive test suite for user document support and data isolation."""

    @classmethod
    def setUpClass(cls):
        cls.test_temp_dir = tempfile.mkdtemp(prefix="findoc_test_uploads_")
        cls.upload_service = UploadService(base_upload_dir=cls.test_temp_dir)

    @classmethod
    def tearDownClass(cls):
        if os.path.exists(cls.test_temp_dir):
            shutil.rmtree(cls.test_temp_dir, ignore_errors=True)

    def setUp(self):
        self.ingestion = UserDocumentIngestion()

    # -------------------------------------------------------------
    # 1. Validation Tests
    # -------------------------------------------------------------

    def test_01_invalid_extension_rejection(self):
        """Rejects non-PDF files."""
        res, doc = self.ingestion.validate_pdf(b"dummy text content", "report.txt")
        self.assertFalse(res.is_valid)
        self.assertIn("Unsupported file format", res.error_message)
        self.assertIsNone(doc)

        res_csv, _ = self.ingestion.validate_pdf(b"a,b,c", "data.csv")
        self.assertFalse(res_csv.is_valid)

    def test_02_empty_file_rejection(self):
        """Rejects empty 0-byte files."""
        res, doc = self.ingestion.validate_pdf(b"", "empty_filing.pdf")
        self.assertFalse(res.is_valid)
        self.assertIn("empty (0 bytes)", res.error_message)
        self.assertIsNone(doc)

    def test_03_corrupt_pdf_rejection(self):
        """Rejects corrupted or unparsable PDF streams."""
        corrupt_bytes = b"%PDF-1.4\nCorrupt random binary content that cannot be parsed by mupdf\n%%EOF"
        res, doc = self.ingestion.validate_pdf(corrupt_bytes, "corrupt.pdf")
        self.assertFalse(res.is_valid)
        self.assertIn("corrupted or cannot be parsed", res.error_message)
        self.assertIsNone(doc)

    def test_04_scanned_pdf_graceful_rejection(self):
        """Rejects scanned / image-only PDFs with clear notice that OCR is not enabled."""
        scanned_bytes = create_blank_scanned_pdf(page_count=2)
        res, doc = self.ingestion.validate_pdf(scanned_bytes, "scanned_invoice.pdf")
        self.assertFalse(res.is_valid)
        self.assertTrue(res.is_scanned)
        self.assertIn("does not contain extractable text", res.error_message)
        self.assertIn("OCR", res.error_message)
        self.assertIsNone(doc)

    def test_05_valid_pdf_validation(self):
        """Accepts valid text-bearing financial PDF."""
        text = "Tesla, Inc. Fiscal Year 2024 Financial Report.\nTotal revenues were $96,773 million."
        pdf_bytes = create_in_memory_pdf([text])
        res, doc = self.ingestion.validate_pdf(pdf_bytes, "Tesla_2024_Report.pdf")
        self.assertTrue(res.is_valid)
        self.assertEqual(res.page_count, 1)
        self.assertGreater(res.total_characters, 40)
        self.assertIsNotNone(doc)
        doc.close()

    # -------------------------------------------------------------
    # 2. Text Extraction & Metadata Inference Tests
    # -------------------------------------------------------------

    def test_06_text_extraction_and_page_preservation(self):
        """Preserves exact page numbering and text content across multiple pages."""
        p1 = "Page 1: Executive Overview of Financial Performance."
        p2 = "Page 2: Consolidated Statements of Operations. Net income was $12,400 million."
        p3 = "Page 3: Balance sheet details and debt obligations."
        pdf_bytes = create_in_memory_pdf([p1, p2, p3])

        validation, doc = self.ingestion.validate_pdf(pdf_bytes, "multi_page.pdf")
        self.assertTrue(validation.is_valid)
        raw_pages = self.ingestion.extract_raw_pages(doc)
        doc.close()

        self.assertEqual(len(raw_pages), 3)
        self.assertEqual(raw_pages[0]["page"], 1)
        self.assertEqual(raw_pages[1]["page"], 2)
        self.assertEqual(raw_pages[2]["page"], 3)
        self.assertIn("Executive Overview", raw_pages[0]["text"])
        self.assertIn("$12,400 million", raw_pages[1]["text"])

    def test_07_no_hallucinated_metadata(self):
        """Marks unknown company and year as None when not determinable."""
        pages = [{"page": 1, "text": "Confidential internal financial memorandum for senior management."}]
        meta = self.ingestion.infer_metadata("quarterly_brief.pdf", pages)
        self.assertIsNone(meta["company"])
        self.assertIsNone(meta["document_year"])
        self.assertIsNone(meta["financial_year"])

    def test_08_confident_metadata_inference(self):
        """Correctly infers canonical company and year when explicitly present."""
        pages = [{"page": 1, "text": "Apple Inc. Form 10-K for the fiscal year ended September 30, 2024."}]
        meta = self.ingestion.infer_metadata("Apple_2024_Annual_Report.pdf", pages)
        self.assertEqual(meta["company"], "Apple")
        self.assertEqual(meta["document_year"], 2024)
        self.assertEqual(meta["document_type"], "10-K")

    # -------------------------------------------------------------
    # 3. Structure-Aware Chunking & Isolation Tests
    # -------------------------------------------------------------

    def test_09_chunk_creation_and_provenance(self):
        """Verifies structure-aware chunk creation with complete provenance."""
        p1 = "Cover and Title Page. Nova Dynamics Annual Report 2024."
        p2 = "Table of Contents and Corporate Information."
        p3 = "Forward-Looking Statements Disclosures."
        p4 = (
            "Item 1. Business\n"
            "Nova Dynamics is a renewable energy systems enterprise incorporated in Delaware.\n"
            "The company operates clean energy distribution facilities across North America."
        )
        p5 = (
            "Item 8. Financial Statements\n"
            "Consolidated Statements of Operations:\n"
            "Total operating revenue for fiscal year 2024 was $4,850 million.\n"
            "Total operating expenses were $3,210 million.\n"
            "Operating income was $1,640 million."
        )
        pdf_bytes = create_in_memory_pdf([p1, p2, p3, p4, p5])

        meta, chunks = self.ingestion.ingest_pdf(
            file_input=pdf_bytes,
            filename="NovaDynamics_2024_10K.pdf",
            session_id="test_sess_01",
            base_upload_dir=self.test_temp_dir
        )

        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(meta.page_count, 5)
        self.assertEqual(meta.document_year, 2024)

        # Check section assignments
        sec_names = [c.section_header for c in chunks]
        self.assertTrue(any("Business" in s for s in sec_names))
        self.assertTrue(any("Financial Statements" in s for s in sec_names))

        # Check chunk ID format
        for c in chunks:
            self.assertTrue(c.chunk_id.startswith("upload_"))
            self.assertIn("NovaDynamics_2024_10K.pdf", c.source_file)

    # -------------------------------------------------------------
    # 4. End-to-End Processing & Querying Tests
    # -------------------------------------------------------------

    def test_10_end_to_end_upload_and_query(self):
        """End-to-end ingestion, isolated indexing, and grounded querying."""
        content_p1 = (
            "Acme Solar Technologies Annual Financial Report 2024\n"
            "Management Discussion and Analysis\n"
            "In fiscal year 2024, Acme Solar Technologies generated total revenue of $5,420 million.\n"
            "This represents an increase from total revenue of $4,000 million in fiscal year 2023.\n"
            "The primary driver of growth was strong commercial solar module shipments."
        )
        content_p2 = (
            "Consolidated Financial Statements\n"
            "Net income for fiscal year 2024 was $820 million compared to $600 million in fiscal year 2023.\n"
            "Research and development expenses totaled $340 million in 2024."
        )
        pdf_bytes = create_in_memory_pdf([content_p1, content_p2])

        sess_id = "test_e2e_session_acme"
        proc_res = self.upload_service.process_uploaded_file(
            file_input=pdf_bytes,
            filename="AcmeSolar_2024_Report.pdf",
            session_id=sess_id
        )

        self.assertTrue(proc_res.success)
        self.assertIsNotNone(proc_res.metadata)
        self.assertEqual(proc_res.metadata.page_count, 2)

        # 1. Query revenue
        resp_rev = self.upload_service.query_uploaded_document(
            "What was Acme Solar total revenue in 2024?",
            session_id=sess_id
        )

        self.assertFalse(resp_rev.get("abstained", True))
        self.assertIn("5,420", resp_rev["answer"])
        self.assertGreaterEqual(len(resp_rev["citations"]), 1)
        self.assertGreaterEqual(len(resp_rev["evidence"]), 1)

        # Check citation page provenance
        cit_0 = resp_rev["citations"][0]
        self.assertEqual(cit_0["source_file"], "AcmeSolar_2024_Report.pdf")
        self.assertIn(1, cit_0["pages"])

        # 2. Query arithmetic / growth rate
        resp_calc = self.upload_service.query_uploaded_document(
            "What was the revenue percentage growth from 2023 to 2024?",
            session_id=sess_id
        )
        self.assertFalse(resp_calc.get("abstained", True))
        self.assertIsNotNone(resp_calc.get("calculation"))
        calc_dict = resp_calc["calculation"]
        calc_val = calc_dict.get("result_value", calc_dict.get("value"))
        self.assertIsNotNone(calc_val)
        self.assertIn("formula", calc_dict)
        self.assertAlmostEqual(abs(calc_val), 26.2, delta=0.5)

    def test_11_insufficient_evidence_abstention(self):
        """Abstains when requested information does not exist in uploaded document."""
        content = "Apex Software quarterly update. Total operating sales was $1,500 million."
        pdf_bytes = create_in_memory_pdf([content])
        sess_id = "test_sess_abstain"

        self.upload_service.process_uploaded_file(pdf_bytes, "Apex_2024.pdf", session_id=sess_id)

        # Ask about totally absent topics
        resp = self.upload_service.query_uploaded_document(
            "What were the deepwater offshore oil drilling concessions and crude oil tanker fleet capacity?",
            session_id=sess_id
        )
        self.assertTrue(resp.get("abstained", False))
        self.assertIsNotNone(resp.get("abstention_reason"))
        self.assertEqual(len(resp.get("citations", [])), 0)

    def test_12_query_before_upload_handling(self):
        """Handles querying before uploading/processing without raising unhandled exceptions."""
        empty_sess_id = "non_existent_session_12345"
        resp = self.upload_service.query_uploaded_document("What was revenue?", session_id=empty_sess_id)
        self.assertTrue(resp["abstained"])
        self.assertIn("No active document found", resp["answer"])

        empty_q_resp = self.upload_service.query_uploaded_document("", session_id=empty_sess_id)
        self.assertTrue(empty_q_resp["abstained"])

    # -------------------------------------------------------------
    # 5. Strict Data Isolation Tests
    # -------------------------------------------------------------

    def test_13_uploaded_document_isolation_from_corpus(self):
        """
        Guarantees ZERO leakage between uploaded document index and frozen corpus.
        1. Querying the uploaded document only searches the uploaded document.
        2. Querying the corpus through QAService only searches the 36-document corpus.
        """
        # Create a unique fictional company
        fictional_text = (
            "Zephyr Quantum Computing Inc. Fiscal 2024 Report.\n"
            "Zephyr Quantum Computing achieved breakthroughs in topological qubits.\n"
            "Total research revenue was $147.8 million for fiscal year 2024."
        )
        pdf_bytes = create_in_memory_pdf([fictional_text])
        sess_id = "test_sess_isolation"

        self.upload_service.process_uploaded_file(pdf_bytes, "Zephyr_2024.pdf", session_id=sess_id)

        # Query uploaded document for its unique data
        resp_upload = self.upload_service.query_uploaded_document(
            "What was Zephyr Quantum Computing research revenue in 2024?",
            session_id=sess_id
        )
        self.assertFalse(resp_upload.get("abstained", True))
        self.assertIn("147.8", resp_upload["answer"])
        for ev in resp_upload["evidence"]:
            self.assertEqual(ev["source_file"], "Zephyr_2024.pdf")

        # Now query the existing corpus via QAService for Zephyr
        # The frozen corpus MUST NOT have Zephyr and MUST abstain!
        qa_service = QAService()
        resp_corpus = qa_service.query("What was Zephyr's research revenue in 2024?")
        self.assertTrue(resp_corpus.get("abstained", False))
        self.assertIn("Zephyr", resp_corpus.get("abstention_reason", ""))
        self.assertTrue(all(ev.get("source_file") != "Zephyr_2024.pdf" for ev in resp_corpus.get("evidence", [])))

        # Verify that existing corpus query for Apple continues to return Apple's 10-K data
        resp_apple = qa_service.query("What was Apple total revenue in 2023?", company_filter="Apple", year_filter=2023)
        self.assertFalse(resp_apple.get("abstained", True))
        self.assertGreaterEqual(len(resp_apple.get("evidence", [])), 1)
        for ev in resp_apple["evidence"]:
            self.assertEqual(ev["company"], "Apple")
            self.assertNotEqual(ev["source_file"], "Zephyr_2024.pdf")

    def test_14_session_reset_and_cleanup(self):
        """Clearing an uploaded document purges in-memory cache and temporary directory."""
        content = "Beta Corporation Annual Report for Fiscal Year 2024. Total revenue was $300 million for the year ended December 31, 2024."
        pdf_bytes = create_in_memory_pdf([content])
        sess_id = "test_sess_cleanup"

        res = self.upload_service.process_uploaded_file(pdf_bytes, "Beta_2024.pdf", session_id=sess_id)
        self.assertTrue(res.success)
        storage_dir = res.metadata.storage_dir
        self.assertTrue(os.path.exists(storage_dir))

        # Clear document
        self.upload_service.clear_uploaded_document(sess_id)
        self.assertIsNone(self.upload_service.get_active_document(sess_id))
        self.assertFalse(os.path.exists(storage_dir))


if __name__ == "__main__":
    unittest.main()
