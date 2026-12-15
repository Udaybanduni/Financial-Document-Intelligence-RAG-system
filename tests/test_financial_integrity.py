"""
Unit & Integration Tests for Financial Token Integrity Audit
============================================================
Financial Document Intelligence & Analysis System (MSE-1)

Ensures that the raw-vs-processed financial token validation is active,
reusable, and rigorously asserts zero content tokens lost or modified.
"""

import os
import sys
import json
import pytest

# Add src folder to sys.path
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

# pyrefly: ignore [missing-import]
from validation.financial_token_audit import audit_document, run_corpus_audit
# pyrefly: ignore [missing-import]
from preprocessing.preprocessor import extract_financial_tokens, validate_financial_tokens


class TestFinancialTokenIntegrity:
    """Test suite verifying provable zero-loss financial token validation."""

    def test_01_single_document_financial_integrity(self):
        """Verify financial token integrity on a single representative document."""
        raw_p = "data/raw/Apple/Apple_2023_10K.pdf"
        proc_p = "data/processed/Apple/Apple_2023_10K.json"

        assert os.path.exists(raw_p), f"Raw file missing: {raw_p}"
        assert os.path.exists(proc_p), f"Processed file missing: {proc_p}"

        result = audit_document(raw_p, proc_p)
        assert result["is_valid"] is True
        assert result["content_tokens_lost"] == 0
        assert result["content_tokens_modified"] == 0
        assert result["raw_tokens_total"] > 0
        assert result["cleaned_tokens_total"] > 0

    def test_02_multi_sector_financial_integrity(self):
        """Verify token integrity across filings from diverse sectors."""
        test_cases = [
            ("data/raw/Tesla/Tesla_2023_10K.pdf", "data/processed/Tesla/Tesla_2023_10K.json"),
            ("data/raw/Walmart/Walmart_2024_10K.pdf", "data/processed/Walmart/Walmart_2024_10K.json"),
            ("data/raw/CocaCola/CocaCola_2023_10K.pdf", "data/processed/CocaCola/CocaCola_2023_10K.json"),
            ("data/raw/Berkshire/berkshire_2024.pdf", "data/processed/Berkshire/Berkshire_2024_10K.json"),
        ]

        for raw_p, proc_p in test_cases:
            assert os.path.exists(raw_p), f"Missing {raw_p}"
            assert os.path.exists(proc_p), f"Missing {proc_p}"
            res = audit_document(raw_p, proc_p)
            assert res["is_valid"] is True, f"Failed audit for {raw_p}"
            assert res["content_tokens_lost"] == 0
            assert res["content_tokens_modified"] == 0

    def test_03_corpus_wide_financial_token_integrity(self):
        """Verify corpus-wide financial token integrity asserting 100% pass across all 36 documents."""
        summary = run_corpus_audit(inventory_path="dataset_inventory.csv", verbose=False)

        assert summary["is_valid"] is True
        assert summary["total_lost_tokens"] == 0
        assert summary["total_modified_tokens"] == 0
        assert summary["failed_documents"] == 0
        assert summary["passed_documents"] == 36
        assert summary["total_raw_tokens"] == 216382
        assert summary["total_cleaned_tokens"] == 212034
        assert summary["total_furniture_tokens"] == 4348

    def test_04_intentional_corruption_detection(self):
        """Verify that dropping or modifying a financial token triggers a validation failure."""
        raw_pages = [{"page": 1, "text": "Revenues were $1,250.5 million, up 14.2% from (350) thousand."}]
        # Cleaned pages with an omitted token ($1,250.5 is missing)
        corrupted_pages = [{"page": 1, "text": "Revenues were up 14.2% from (350) thousand."}]

        report = validate_financial_tokens(raw_pages=raw_pages, cleaned_pages=corrupted_pages)
        assert report["is_valid"] is False
        assert report["content_tokens_lost"] == 1
        assert "$1,250.5" in report["lost_details"]

        # Cleaned pages with an altered token ($1,250.5 changed to $1,250.9)
        altered_pages = [{"page": 1, "text": "Revenues were $1,250.9 million, up 14.2% from (350) thousand."}]
        report_alt = validate_financial_tokens(raw_pages=raw_pages, cleaned_pages=altered_pages)
        assert report_alt["is_valid"] is False
        assert report_alt["content_tokens_lost"] == 1
        assert report_alt["content_tokens_modified"] == 1

    def test_05_complex_financial_tokens_extracted(self):
        """Verify regex extraction of currencies, percentages, negatives, and large numbers."""
        sample_text = (
            "Operating expenses: $(1,234.56), operating margin improved +12.8%, "
            "long-term debt totaled $50,000,000 with interest of 3.25% and "
            "loss per share of $(0.45)."
        )
        tokens = extract_financial_tokens(sample_text)
        assert "$(1,234.56)" in tokens or "(1,234.56)" in tokens
        assert "12.8%" in tokens
        assert "$50,000,000" in tokens
        assert "3.25%" in tokens
        assert "$(0.45)" in tokens or "(0.45)" in tokens
