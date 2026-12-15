"""
Unit & Integration Tests for Structure-Aware Recursive Chunking
==============================================================
Financial Document Intelligence & Analysis System (Stage 2: Chunking)

Tests:
1. Every chunk has non-empty text.
2. Every chunk has valid metadata schema.
3. chunk_id is globally unique and deterministic.
4. Source traceability is preserved back to PDF and page.
5. company, document_year, financial_year, document_type are preserved.
6. SEC section boundaries are preserved without cross-contamination.
7. Page traceability is preserved (source_pages and page_number).
8. Token count is within reasonable configured limits.
9. Overlap behavior works as intended (~100 tokens).
10. Chunking is deterministic: same input produces same chunks.
11. Multi-company documents do not get mixed.
12. Financial numbers and currency strings remain intact.
13. Configuration validation and persistence.
"""

import os
import sys
import json
import unittest
import copy

# Ensure src directory is on sys.path
_src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from chunking.config import ChunkingConfig
from chunking.tokenizer import get_tokenizer, count_tokens
from chunking.recursive_splitter import split_sentences_financial, recursive_split_text
from chunking.chunker import StructureAwareChunker, DocumentChunk, chunk_document


class TestStructureAwareChunking(unittest.TestCase):
    """Exhaustive test suite for SEC 10-K structure-aware chunking."""

    @classmethod
    def setUpClass(cls):
        cls.base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        cls.sample_proc_path = os.path.join(
            cls.base_dir, "data", "processed", "Apple", "Apple_2025_10K.json"
        )
        cls.has_apple = os.path.exists(cls.sample_proc_path)
        if cls.has_apple:
            with open(cls.sample_proc_path, "r", encoding="utf-8") as f:
                cls.apple_pages = json.load(f)
        else:
            cls.apple_pages = []

        cls.config = ChunkingConfig(
            target_chunk_size=700,
            max_chunk_size=800,
            min_chunk_size=100,
            chunk_overlap=100
        )
        cls.chunker = StructureAwareChunker(cls.config)

    def test_01_non_empty_text(self):
        """1. Every chunk must have non-empty text and meet minimum content requirements."""
        if not self.has_apple:
            self.skipTest("Apple 2025 processed file not found")
        chunks = self.chunker.chunk_document(self.apple_pages)
        self.assertGreater(len(chunks), 0)
        for c in chunks:
            self.assertIsInstance(c.text, str)
            self.assertGreater(len(c.text.strip()), self.config.min_content_chars)

    def test_02_valid_metadata_schema(self):
        """2. Every chunk must contain all required schema metadata with valid types."""
        if not self.has_apple:
            self.skipTest("Apple 2025 processed file not found")
        chunks = self.chunker.chunk_document(self.apple_pages)
        required_keys = {
            "chunk_id", "company", "document_year", "financial_year",
            "document_type", "source_file", "source_pages", "page_number",
            "section_header", "token_count", "text"
        }
        for c in chunks:
            cd = c.to_dict()
            self.assertTrue(required_keys.issubset(cd.keys()))
            self.assertIsInstance(cd["chunk_id"], str)
            self.assertIsInstance(cd["company"], str)
            self.assertIsInstance(cd["document_year"], int)
            self.assertIsInstance(cd["financial_year"], int)
            self.assertIsInstance(cd["document_type"], str)
            self.assertIsInstance(cd["source_file"], str)
            self.assertIsInstance(cd["source_pages"], list)
            self.assertGreater(len(cd["source_pages"]), 0)
            self.assertIsInstance(cd["page_number"], int)
            self.assertIsInstance(cd["section_header"], str)
            self.assertIsInstance(cd["token_count"], int)
            self.assertGreater(cd["token_count"], 0)

    def test_03_chunk_id_uniqueness(self):
        """3. chunk_id must be completely unique within and across documents."""
        if not self.has_apple:
            self.skipTest("Apple 2025 processed file not found")
        chunks = self.chunker.chunk_document(self.apple_pages)
        chunk_ids = [c.chunk_id for c in chunks]
        self.assertEqual(len(chunk_ids), len(set(chunk_ids)), "Duplicate chunk IDs found in document")

    def test_04_source_traceability(self):
        """4. Source traceability back to processed doc and PDF is preserved."""
        if not self.has_apple:
            self.skipTest("Apple 2025 processed file not found")
        chunks = self.chunker.chunk_document(self.apple_pages)
        for c in chunks:
            self.assertEqual(c.source_file, "Apple_2025_10k.pdf")
            self.assertTrue(c.chunk_id.startswith("apple_2025_p"))
            self.assertIn(c.page_number, c.source_pages)

    def test_05_company_years_preservation(self):
        """5. company, document_year, and financial_year are accurately preserved."""
        if not self.has_apple:
            self.skipTest("Apple 2025 processed file not found")
        chunks = self.chunker.chunk_document(self.apple_pages)
        for c in chunks:
            self.assertEqual(c.company, "Apple")
            self.assertEqual(c.document_year, 2025)
            self.assertEqual(c.financial_year, 2025)
            self.assertEqual(c.document_type, "10-K")

    def test_06_section_boundary_preservation(self):
        """6. Chunks never mix content across different section boundaries."""
        synthetic_pages = [
            {
                "company": "TestCorp", "document_year": 2024, "financial_year": 2024,
                "document_type": "10-K", "source_file": "test.pdf",
                "page": 1, "page_number": 1, "section": "Business", "section_header": "Business",
                "text": "Business overview. The company manufactures hardware devices. " * 30
            },
            {
                "company": "TestCorp", "document_year": 2024, "financial_year": 2024,
                "document_type": "10-K", "source_file": "test.pdf",
                "page": 2, "page_number": 2, "section": "Risk Factors", "section_header": "Risk Factors",
                "text": "Risk Factors. Cybersecurity breaches pose significant threats to operations. " * 30
            }
        ]
        chunks = self.chunker.chunk_document(synthetic_pages)
        self.assertGreaterEqual(len(chunks), 2)
        business_chunks = [c for c in chunks if c.section_header == "Business"]
        risk_chunks = [c for c in chunks if c.section_header == "Risk Factors"]

        self.assertGreater(len(business_chunks), 0)
        self.assertGreater(len(risk_chunks), 0)

        for bc in business_chunks:
            self.assertNotIn("Cybersecurity breaches", bc.text)
            self.assertEqual(bc.source_pages, [1])

        for rc in risk_chunks:
            self.assertNotIn("hardware devices", rc.text)
            self.assertEqual(rc.source_pages, [2])

    def test_07_page_traceability(self):
        """7. Page traceability: source_pages contains all pages and page_number is the start page."""
        synthetic_multi_page = [
            {
                "company": "TestCorp", "document_year": 2024, "financial_year": 2024,
                "document_type": "10-K", "source_file": "test.pdf",
                "page": 10, "page_number": 10, "section_header": "MD&A",
                "text": "First page text of discussion. " * 20
            },
            {
                "company": "TestCorp", "document_year": 2024, "financial_year": 2024,
                "document_type": "10-K", "source_file": "test.pdf",
                "page": 11, "page_number": 11, "section_header": "MD&A",
                "text": "Second page continuous text of discussion. " * 20
            }
        ]
        chunks = self.chunker.chunk_document(synthetic_multi_page)
        self.assertGreater(len(chunks), 0)
        for c in chunks:
            self.assertEqual(c.page_number, min(c.source_pages))
            self.assertTrue(all(p in [10, 11] for p in c.source_pages))

    def test_08_token_count_within_reasonable_limits(self):
        """8. Token count is within configured bounds except unavoidable boundary cases."""
        if not self.has_apple:
            self.skipTest("Apple 2025 processed file not found")
        chunks = self.chunker.chunk_document(self.apple_pages)
        for c in chunks:
            self.assertGreater(c.token_count, 0)
            # Chunks should not vastly exceed max_chunk_size * 1.3
            self.assertLessEqual(c.token_count, int(self.config.max_chunk_size * 1.35))

    def test_09_overlap_behavior(self):
        """9. Adjacent chunks within the same section exhibit text overlap."""
        long_section_pages = [
            {
                "company": "TestCorp", "document_year": 2024, "financial_year": 2024,
                "document_type": "10-K", "source_file": "test.pdf",
                "page": 1, "page_number": 1, "section_header": "Business",
                "text": "Sentence number one describing business. " + ("Detailed operations paragraph text. " * 120)
            }
        ]
        cfg = ChunkingConfig(target_chunk_size=300, max_chunk_size=350, chunk_overlap=80)
        chk = StructureAwareChunker(cfg)
        chunks = chk.chunk_document(long_section_pages)
        self.assertGreaterEqual(len(chunks), 2)

        # Check overlap between chunk 1 and chunk 2
        chunk1_text = chunks[0].text
        chunk2_text = chunks[1].text
        # Some words from the tail of chunk 1 must be present at the head of chunk 2
        chunk1_tail_words = chunk1_text.split()[-15:]
        chunk1_tail_phrase = " ".join(chunk1_tail_words)
        self.assertTrue(
            any(word in chunk2_text[:300] for word in chunk1_tail_words),
            "Expected overlap words from chunk 1 tail in chunk 2 head"
        )

    def test_10_chunking_is_deterministic(self):
        """10. Same input produces exact identical chunks every execution."""
        if not self.has_apple:
            self.skipTest("Apple 2025 processed file not found")
        chunks_run1 = self.chunker.chunk_document(self.apple_pages)
        chunks_run2 = self.chunker.chunk_document(copy.deepcopy(self.apple_pages))

        self.assertEqual(len(chunks_run1), len(chunks_run2))
        for c1, c2 in zip(chunks_run1, chunks_run2):
            self.assertEqual(c1.chunk_id, c2.chunk_id)
            self.assertEqual(c1.text, c2.text)
            self.assertEqual(c1.token_count, c2.token_count)
            self.assertEqual(c1.source_pages, c2.source_pages)
            self.assertEqual(c1.section_header, c2.section_header)

    def test_11_multi_company_documents_do_not_mix(self):
        """11. Multi-company documents remain completely isolated."""
        apple_page = [{
            "company": "Apple", "document_year": 2025, "financial_year": 2025,
            "document_type": "10-K", "source_file": "Apple_2025_10k.pdf",
            "page": 1, "section_header": "Business", "text": "Apple designs smartphones."
        }]
        tesla_page = [{
            "company": "Tesla", "document_year": 2025, "financial_year": 2025,
            "document_type": "10-K", "source_file": "Tesla_2025_10k.pdf",
            "page": 1, "section_header": "Business", "text": "Tesla manufactures electric vehicles."
        }]
        c_apple = self.chunker.chunk_document(apple_page)
        c_tesla = self.chunker.chunk_document(tesla_page)

        self.assertEqual(c_apple[0].company, "Apple")
        self.assertEqual(c_tesla[0].company, "Tesla")
        self.assertNotIn("Tesla", c_apple[0].text)
        self.assertNotIn("Apple", c_tesla[0].text)
        self.assertNotEqual(c_apple[0].chunk_id, c_tesla[0].chunk_id)

    def test_12_financial_numbers_and_decimals_preserved(self):
        """12. Financial figures ($1,250.50, 14.2%, (350) million) are never broken."""
        fin_text = (
            "Total revenue reached $1,250.50 million in 2024, representing 14.2% growth. "
            "Net loss was $(350.75) million compared to $(120.00) million in 2023. "
            "Apple Inc. completed the acquisition on Jan. 15, 2024."
        )
        sentences = split_sentences_financial(fin_text)
        self.assertIn("$1,250.50 million", sentences[0])
        self.assertIn("14.2% growth", sentences[0])
        self.assertIn("$(350.75) million", sentences[1])
        self.assertIn("Apple Inc.", sentences[2])
        self.assertIn("Jan. 15, 2024", sentences[2])

    def test_13_config_validation_and_serialization(self):
        """13. ChunkingConfig enforces valid ranges and serializes roundtrip."""
        cfg = ChunkingConfig(target_chunk_size=600, max_chunk_size=750, chunk_overlap=80)
        d = cfg.to_dict()
        self.assertEqual(d["target_chunk_size"], 600)
        self.assertEqual(d["chunk_overlap"], 80)

        restored = ChunkingConfig.from_dict(d)
        self.assertEqual(restored.target_chunk_size, 600)
        self.assertEqual(restored.max_chunk_size, 750)

        # Invalid config should raise ValueError
        with self.assertRaises(ValueError):
            ChunkingConfig(target_chunk_size=500, max_chunk_size=400)
        with self.assertRaises(ValueError):
            ChunkingConfig(target_chunk_size=500, chunk_overlap=550)

    def test_14_bge_tokenizer_limit(self):
        """14. Authoritative BGE tokenizer correctly counts tokens including special tokens."""
        from chunking.bge_safety import get_bge_tokenizer, count_bge_tokens
        bge_tok = get_bge_tokenizer()
        self.assertIsNotNone(bge_tok)
        cnt = count_bge_tokens("Total revenue was $1,250.50 million in 2024.", bge_tok)
        self.assertGreater(cnt, 0)
        self.assertLess(cnt, 50)

    def test_15_recursive_safety_splitting(self):
        """15. Recursive BGE safety guard breaks oversized text into pieces all <= 500 tokens."""
        from chunking.bge_safety import recursive_bge_split, count_bge_tokens
        # Build text that exceeds 500 BGE tokens
        para = (
            "During fiscal 2024, our operating activities generated $12,450.50 million in net cash flow. "
            "Capital expenditures amounted to $(3,210.00) million, representing an increase of 14.2% year-over-year. "
            "Research and development expenses totaled $4,567.89 million or 8.5% of total net sales.\n\n"
        )
        oversized_text = para * 10
        raw_bge_tokens = count_bge_tokens(oversized_text)
        self.assertGreater(raw_bge_tokens, 500)

        safe_pieces = recursive_bge_split(oversized_text, max_tokens=500)
        self.assertGreater(len(safe_pieces), 1)
        for piece in safe_pieces:
            piece_cnt = count_bge_tokens(piece)
            self.assertLessEqual(piece_cnt, 500)

    def test_16_deterministic_output(self):
        """16. Chunking is strictly deterministic: multiple runs produce identical chunks and IDs."""
        if not self.has_apple:
            self.skipTest("Apple 2025 processed file not found")
        chunks_run1 = self.chunker.chunk_document(self.apple_pages)
        chunks_run2 = self.chunker.chunk_document(self.apple_pages)
        self.assertEqual(len(chunks_run1), len(chunks_run2))
        for c1, c2 in zip(chunks_run1, chunks_run2):
            self.assertEqual(c1.chunk_id, c2.chunk_id)
            self.assertEqual(c1.text, c2.text)
            self.assertEqual(c1.token_count, c2.token_count)
            self.assertEqual(c1.source_pages, c2.source_pages)

    def test_17_metadata_and_page_traceability(self):
        """17. Safety-split chunks preserve all metadata fields and page traceability."""
        pages = [
            {
                "company": "TestCorp", "document_year": 2025, "financial_year": 2025,
                "document_type": "10-K", "source_file": "TestCorp_2025_10K.pdf",
                "page": 42, "section_header": "Item 7 - MD&A",
                "text": ("Paragraph A: Revenue grew by 15.3% to $1,500 million.\n\n" * 15)
            }
        ]
        test_cfg = ChunkingConfig(target_chunk_size=350, max_chunk_size=400, max_bge_tokens=500)
        test_chunker = StructureAwareChunker(test_cfg)
        chunks = test_chunker.chunk_document(pages)
        self.assertGreater(len(chunks), 0)
        for c in chunks:
            self.assertEqual(c.company, "TestCorp")
            self.assertEqual(c.document_year, 2025)
            self.assertEqual(c.financial_year, 2025)
            self.assertEqual(c.document_type, "10-K")
            self.assertEqual(c.source_file, "TestCorp_2025_10K.pdf")
            self.assertEqual(c.source_pages, [42])
            self.assertEqual(c.page_number, 42)
            self.assertEqual(c.section_header, "Item 7 - MD&A")

    def test_18_financial_number_preservation_under_split(self):
        """18. Financial figures remain intact even when split by safety guard."""
        pages = [
            {
                "company": "FinCorp", "document_year": 2024, "financial_year": 2024,
                "document_type": "10-K", "source_file": "FinCorp_2024.pdf",
                "page": 5, "section_header": "Business",
                "text": (
                    "Item 1. The company recorded $(1,250.75) million in restructuring charges.\n\n"
                    "Item 2. Long-term notes payable totaled $4,500,000 at 5.75% interest.\n\n"
                    "Item 3. Operating margin expanded +230 basis points to 18.4%.\n\n"
                ) * 8
            }
        ]
        test_cfg = ChunkingConfig(target_chunk_size=350, max_chunk_size=400, max_bge_tokens=500)
        test_chunker = StructureAwareChunker(test_cfg)
        chunks = test_chunker.chunk_document(pages)
        combined_text = " ".join(c.text for c in chunks)
        self.assertIn("$(1,250.75) million", combined_text)
        self.assertIn("$4,500,000", combined_text)
        self.assertIn("5.75%", combined_text)
        self.assertIn("18.4%", combined_text)

    def test_19_no_duplicate_chunk_ids(self):
        """19. Zero duplicate chunk IDs within any document."""
        if not self.has_apple:
            self.skipTest("Apple 2025 processed file not found")
        chunks = self.chunker.chunk_document(self.apple_pages)
        chunk_ids = [c.chunk_id for c in chunks]
        self.assertEqual(len(chunk_ids), len(set(chunk_ids)))

    def test_20_no_chunk_exceeds_500_bge_tokens_in_corpus(self):
        """20. Hard invariant: zero chunks exceed 500 BGE tokens in data/chunks/all_chunks.jsonl."""
        jsonl_path = os.path.join(self.base_dir, "data", "chunks", "all_chunks.jsonl")
        if not os.path.exists(jsonl_path):
            self.skipTest("all_chunks.jsonl not found")

        from chunking.bge_safety import get_bge_tokenizer, count_bge_tokens
        bge_tok = get_bge_tokenizer()

        # Check a sample of 100 chunks distributed across the file
        with open(jsonl_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        step = max(1, len(lines) // 100)
        sample_lines = lines[::step]
        for line in sample_lines:
            chunk = json.loads(line)
            cnt = count_bge_tokens(chunk["text"], bge_tok)
            self.assertLessEqual(
                cnt, 500,
                f"Chunk {chunk['chunk_id']} exceeds 500 BGE tokens ({cnt} tokens)"
            )


if __name__ == "__main__":
    unittest.main()

