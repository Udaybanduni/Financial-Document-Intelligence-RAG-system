"""
Unit Tests for Stage 9: Benchmark Loader & Schema Validator
===========================================================
Validates:
  - Loading production benchmark_v1.jsonl
  - Discovered category counts
  - Category filtering
  - Company filtering
  - Schema validation failure on missing required fields
  - Schema validation failure on invalid category
  - FileNotFoundError on missing file
"""

import os
import sys
import tempfile
import unittest

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from evaluation.benchmark_loader import BenchmarkLoader


class TestBenchmarkLoader(unittest.TestCase):

    def test_load_default_benchmark_v1(self):
        """Verifies that the default benchmark_v1.jsonl loads and contains exactly 130 cases."""
        cases = BenchmarkLoader.load_benchmark()
        self.assertEqual(len(cases), 130)
        counts = BenchmarkLoader.get_category_counts(cases)
        self.assertEqual(counts["retrieval"], 30)
        self.assertEqual(counts["rag_qa"], 30)
        self.assertEqual(counts["grounding"], 20)
        self.assertEqual(counts["analytics"], 20)
        self.assertEqual(counts["intelligence"], 15)
        self.assertEqual(counts["risk"], 15)

    def test_filter_by_category(self):
        """Verifies filtering by category."""
        ret_cases = BenchmarkLoader.load_benchmark(categories=["retrieval"])
        self.assertEqual(len(ret_cases), 30)
        for c in ret_cases:
            self.assertEqual(c.category, "retrieval")

    def test_filter_by_company(self):
        """Verifies filtering by company."""
        apple_cases = BenchmarkLoader.load_benchmark(companies=["Apple"])
        self.assertTrue(len(apple_cases) > 0)
        for c in apple_cases:
            match = (c.company and c.company.lower() == "apple") or (c.companies and any(co.lower() == "apple" for co in c.companies))
            self.assertTrue(match)

    def test_schema_validation_missing_required_field(self):
        """Verifies that missing required fields trigger validation errors."""
        invalid_data = {"id": "TEST_01", "category": "retrieval"}  # missing 'query'
        is_valid, err = BenchmarkLoader.validate_case_dict(invalid_data)
        self.assertFalse(is_valid)
        self.assertIn("Missing or empty required field: 'query'", err)

    def test_schema_validation_invalid_category(self):
        """Verifies that invalid category strings trigger validation errors."""
        invalid_data = {"id": "TEST_01", "category": "not_a_real_category", "query": "hello"}
        is_valid, err = BenchmarkLoader.validate_case_dict(invalid_data)
        self.assertFalse(is_valid)
        self.assertIn("Invalid category", err)

    def test_load_missing_file_raises_not_found(self):
        """Verifies that attempting to load a non-existent file raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            BenchmarkLoader.load_benchmark("/path/to/non_existent_file.jsonl")


if __name__ == "__main__":
    unittest.main()
