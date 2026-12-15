import os
import sys
import json
import unittest
import pandas as pd

# Ensure src directory is on sys.path
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

# pyrefly: ignore [missing-import]
from preprocessing.section_detector import detect_item_section, detect_note
# pyrefly: ignore [missing-import]
from preprocessing.preprocessor import extract_financial_tokens, clean_page, validate_financial_tokens


class TestMultiCompanyIntegrity(unittest.TestCase):
    """
    Validation and regression tests for multi-company dataset expansion.
    """

    def setUp(self):
        self.base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.raw_dir = os.path.join(self.base_dir, "data", "raw")
        self.proc_dir = os.path.join(self.base_dir, "data", "processed")
        self.inv_path = os.path.join(self.base_dir, "experiments", "dataset", "dataset_inventory.csv")

    def test_01_all_companies_present_in_inventory(self):
        """All active companies must be discovered and present in dataset_inventory.csv."""
        self.assertTrue(os.path.exists(self.inv_path), "dataset_inventory.csv not found")
        df = pd.read_csv(self.inv_path)
        companies = set(df["company"].unique())
        self.assertGreaterEqual(len(companies), 11, "Must contain at least 11 discovered companies")
        self.assertGreaterEqual(len(df), 36, "Inventory must contain at least 36 documents")

    def test_02_raw_and_processed_file_pairs_exist(self):
        """Every document in dataset_inventory.csv must have existing raw PDF and processed JSON files."""
        df = pd.read_csv(self.inv_path)
        raw_col = "raw_path" if "raw_path" in df.columns else "raw_file_path"
        proc_col = "processed_path" if "processed_path" in df.columns else "processed_file_path"
        for _, row in df.iterrows():
            raw_path = os.path.join(self.base_dir, row[raw_col])
            proc_path = os.path.join(self.base_dir, row[proc_col])
            self.assertTrue(os.path.exists(raw_path), f"Raw file missing: {raw_path}")
            self.assertTrue(os.path.exists(proc_path), f"Processed file missing: {proc_path}")

    def test_03_processed_json_schema_validity(self):
        """Every processed JSON document must follow the required schema and contain non-empty text."""
        df = pd.read_csv(self.inv_path)
        proc_col = "processed_path" if "processed_path" in df.columns else "processed_file_path"
        required_keys = {
            "company", "document_year", "financial_year", "document_type",
            "source", "source_file", "page", "page_number", "section", "section_header", "text"
        }
        for _, row in df.iterrows():
            proc_path = os.path.join(self.base_dir, row[proc_col])
            with open(proc_path, "r", encoding="utf-8") as f:
                pages = json.load(f)
            self.assertGreater(len(pages), 0, f"No pages found in {proc_path}")
            for p in pages:
                self.assertTrue(required_keys.issubset(p.keys()), f"Missing keys in {proc_path} page {p.get('page')}")
                self.assertEqual(p["company"], row["company"])
                self.assertIsInstance(p["page"], int)
                self.assertIsInstance(p["text"], str)
                self.assertGreater(len(p["text"].strip()), 0, f"Empty page in {proc_path}")

    def test_04_tesla_walmart_cocacola_section_detection(self):
        """Verify section detector functions accurately on text styles from new companies."""
        # Tesla Item heading
        tsla_text = "Item 1. Business\nTesla designs, develops, manufactures..."
        self.assertEqual(detect_item_section(tsla_text), "Business")

        # Walmart Item heading
        wmt_text = "Item 7. Management's Discussion and Analysis of Financial Condition..."
        self.assertEqual(detect_item_section(wmt_text), "Management's Discussion and Analysis")

        # CocaCola Item 8 heading
        ko_text = "ITEM 8. FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA\nConsolidated Statements of Income..."
        self.assertEqual(detect_item_section(ko_text), "Financial Statements")

        # CocaCola Note style
        ko_note = "Note 1 – Summary of Significant Accounting Policies\nDescription of business..."
        self.assertEqual(detect_note(ko_note), "Note 1 - Summary of Significant Accounting Policies")

        # Walmart Note style (hyphenated)
        wmt_note = "Note 2 - Net Sales and Revenues\nRevenues from contracts..."
        self.assertEqual(detect_note(wmt_note), "Note 2 - Net Sales and Revenues")

    def test_05_financial_tokens_preservation_new_companies(self):
        """Financial figures for newly added companies must be completely preserved."""
        # Tesla automotive sales & numbers
        tsla_stmt = "Automotive regulatory credits were $1,790 million in 2023, up 15% from $1,556 million in 2022."
        cleaned, _ = clean_page(tsla_stmt)
        tokens = extract_financial_tokens(cleaned)
        self.assertIn("$1,790", tokens)
        self.assertIn("$1,556", tokens)
        self.assertIn("15%", tokens)
        self.assertIn("2023", tokens)
        self.assertIn("2022", tokens)

        # Walmart revenue figures
        wmt_stmt = "Total revenues were $648,125 million for fiscal 2024 with operating income of $27,011 million."
        cleaned_wmt, _ = clean_page(wmt_stmt)
        tokens_wmt = extract_financial_tokens(cleaned_wmt)
        self.assertIn("$648,125", tokens_wmt)
        self.assertIn("$27,011", tokens_wmt)
        self.assertIn("2024", tokens_wmt)


if __name__ == "__main__":
    unittest.main()
