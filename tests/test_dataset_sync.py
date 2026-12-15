import os
import sys
import unittest
import pandas as pd
import json

# Ensure src directory is on sys.path
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from preprocessing.document_processor import parse_metadata_from_path
from preprocessing.sync_dataset import (
    discover_raw_documents,
    compute_file_sha256,
    detect_document_status,
    load_previous_manifest
)


class TestDatasetSynchronization(unittest.TestCase):
    """
    Tests for dynamic dataset discovery, incremental synchronization, and SHA-256 tracking.
    """

    def setUp(self):
        self.base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.raw_dir = os.path.join(self.base_dir, "data", "raw")
        self.proc_dir = os.path.join(self.base_dir, "data", "processed")
        self.inv_path = os.path.join(self.base_dir, "dataset_inventory.csv")

    def test_01_dynamic_discovery_finds_all_companies(self):
        """Dynamic discovery must discover all active PDF files and companies without hardcoding."""
        docs = discover_raw_documents(self.raw_dir)
        self.assertEqual(len(docs), 36, f"Expected 36 raw documents, found {len(docs)}")
        companies = set(d["company"] for d in docs)
        self.assertGreaterEqual(len(companies), 11)
        expected_companies = {
            "Alphabet", "Amazon", "Apple", "Berkshire", "CocaCola",
            "Meta", "Microsoft", "Nvidia", "Tesla", "Walmart", "jpMorgan"
        }
        self.assertTrue(expected_companies.issubset(companies))

    def test_02_sha256_hash_computed_for_all_files(self):
        """Every discovered document must have a valid 64-char hexadecimal SHA-256 hash."""
        docs = discover_raw_documents(self.raw_dir)
        for d in docs:
            self.assertIn("sha256", d)
            self.assertEqual(len(d["sha256"]), 64)
            self.assertTrue(all(c in "0123456789abcdef" for c in d["sha256"].lower()))

    def test_03_metadata_parsing_handles_varied_schemes(self):
        """Metadata extraction correctly handles different naming styles."""
        test_cases = [
            ("data/raw/Alphabet/alphabet_2024.pdf", "Alphabet", 2024, "10-K"),
            ("data/raw/Meta/meta_2025.pdf", "Meta", 2025, "10-K"),
            ("data/raw/jpMorgan/jpMorgan_2026.pdf", "jpMorgan", 2026, "10-K"),
            ("data/raw/Amazon/Amazon_2023_10K.pdf", "Amazon", 2023, "10-K"),
            ("data/raw/Nvidia/nvidia_2023.pdf", "Nvidia", 2023, "10-K"),
            ("data/raw/Walmart/walmart_2023.pdf", "Walmart", 2023, "10-K"),
        ]
        for path, exp_comp, exp_year, exp_type in test_cases:
            meta = parse_metadata_from_path(path)
            self.assertEqual(meta["company"], exp_comp, f"Failed company for {path}")
            self.assertEqual(meta["document_year"], exp_year, f"Failed year for {path}")
            self.assertEqual(meta["document_type"], exp_type, f"Failed type for {path}")

    def test_04_unchanged_status_when_hash_matches(self):
        """Documents with matching SHA-256 hashes and existing outputs must be tagged UNCHANGED."""
        manifest = load_previous_manifest(self.inv_path)
        docs = discover_raw_documents(self.raw_dir)
        # Test one known file
        amazon_doc = next(d for d in docs if d["source_file"] == "Amazon_2023_10K.pdf")
        status, _ = detect_document_status(amazon_doc, self.proc_dir, manifest)
        self.assertEqual(status, "UNCHANGED")

    def test_05_inventory_csv_contains_all_active_files(self):
        """dataset_inventory.csv must list all 36 active files with valid status."""
        self.assertTrue(os.path.exists(self.inv_path))
        df = pd.read_csv(self.inv_path)
        self.assertEqual(len(df), 36)
        valid_statuses = {"UNCHANGED", "PROCESSED", "NEW", "UPDATED"}
        for _, r in df.iterrows():
            self.assertIn(r["status"], valid_statuses)
            self.assertGreater(r["page_count"], 0)
            self.assertGreater(r["processed_page_count"], 0)
            self.assertGreater(r["word_count"], 0)

    def test_06_dataset_manifest_json_structure_and_version(self):
        """dataset_manifest.json must exist, have manifest_version 1.0.0 and valid aggregates."""
        manifest_path = os.path.join(self.base_dir, "dataset_manifest.json")
        self.assertTrue(os.path.exists(manifest_path), "dataset_manifest.json missing")
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertEqual(manifest.get("manifest_version"), "1.0.0")
        metrics = manifest.get("corpus_metrics", {})
        self.assertEqual(metrics.get("total_documents"), 36)
        self.assertEqual(metrics.get("total_companies"), 11)
        self.assertEqual(metrics.get("financial_token_loss_rate_pct"), 0.0)
        self.assertEqual(len(manifest.get("documents", [])), 36)

    def test_07_financial_year_present_and_conceptually_separate(self):
        """Inventory must track financial_year conceptually separate from document_year."""
        df = pd.read_csv(self.inv_path)
        self.assertIn("financial_year", df.columns)
        # Verify Alphabet 2024 filing covers FY 2023
        alpha_24 = df[df["source_file"] == "alphabet_2024.pdf"].iloc[0]
        self.assertEqual(int(alpha_24["document_year"]), 2024)
        self.assertEqual(int(alpha_24["financial_year"]), 2023)

    def test_08_page_level_traceability_metadata(self):
        """Every processed page must preserve full traceability metadata fields."""
        sample_path = os.path.join(self.proc_dir, "Apple", "Apple_2023_10K.json")
        self.assertTrue(os.path.exists(sample_path))
        with open(sample_path, "r", encoding="utf-8") as f:
            pages = json.load(f)
        required_keys = {"company", "document_year", "financial_year", "source_file", "page_number", "section_header", "text"}
        for p in pages:
            for k in required_keys:
                self.assertIn(k, p, f"Missing required page metadata key '{k}'")

    def test_09_dry_run_execution(self):
        """Dry-run must detect status without altering files."""
        from preprocessing.sync_dataset import run_dry_run_sync
        dry_res = run_dry_run_sync(raw_dir=self.raw_dir, processed_dir=self.proc_dir, inventory_path=self.inv_path)
        self.assertTrue(dry_res["is_dry_run"])
        self.assertEqual(dry_res["counts"]["UNCHANGED"], 36)
        self.assertEqual(dry_res["counts"]["NEW"], 0)
        self.assertEqual(dry_res["counts"]["UPDATED"], 0)
        self.assertEqual(dry_res["counts"]["REMOVED"], 0)


if __name__ == "__main__":
    unittest.main()

