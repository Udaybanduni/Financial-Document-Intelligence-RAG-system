import os
import sys
import unittest

# Ensure src and root directories are on sys.path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
src_dir = os.path.join(repo_root, "src")
for p in (repo_root, src_dir):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src.preprocessing.preprocessor import (
        clean_page,
        detect_repeated_lines,
        remove_repeated_furniture,
        repair_line_break_hyphenation,
        repair_case_joined_words,
        repair_joined_words,
        clean_whitespace,
        is_numeric_or_financial_line,
        extract_financial_tokens,
        validate_financial_tokens,
        is_established_word
    )
except ImportError:
    from preprocessing.preprocessor import (
        clean_page,
        detect_repeated_lines,
        remove_repeated_furniture,
        repair_line_break_hyphenation,
        repair_case_joined_words,
        repair_joined_words,
        clean_whitespace,
        is_numeric_or_financial_line,
        extract_financial_tokens,
        validate_financial_tokens,
        is_established_word
    )


class TestFinancialPreprocessor(unittest.TestCase):

    def test_01_company_patents_unchanged(self):
        """TEST 1: The Company has significant patents. -> Must remain unchanged."""
        text = "The Company has significant patents."
        cleaned, _ = clean_page(text)
        self.assertEqual(cleaned, "The Company has significant patents.")

    def test_02_company_operates_in_markets_unchanged(self):
        """TEST 2: The Company currently operates in markets. -> Must remain unchanged."""
        text = "The Company currently operates in markets."
        cleaned, _ = clean_page(text)
        self.assertEqual(cleaned, "The Company currently operates in markets.")

    def test_03_percentage_preservation(self):
        """TEST 3: Revenue increased by 5%. -> Must preserve 5%."""
        text = "Revenue increased by 5%."
        cleaned, _ = clean_page(text)
        self.assertIn("5%", cleaned)
        tokens = extract_financial_tokens(cleaned)
        self.assertIn("5%", tokens)

    def test_04_currency_and_numbers_preservation(self):
        """TEST 4: Total assets were $352,583 million. -> Must preserve $352,583."""
        text = "Total assets were $352,583 million."
        cleaned, _ = clean_page(text)
        self.assertIn("$352,583", cleaned)
        tokens = extract_financial_tokens(cleaned)
        self.assertIn("$352,583", tokens)

    def test_05_fiscal_years_preservation(self):
        """TEST 5: Fiscal years include 2021, 2022 and 2023. -> Must preserve all years."""
        text = "Fiscal years include 2021, 2022 and 2023."
        cleaned, _ = clean_page(text)
        tokens = extract_financial_tokens(cleaned)
        self.assertIn("2021", tokens)
        self.assertIn("2022", tokens)
        self.assertIn("2023", tokens)

    def test_06_line_break_hyphenation_repair(self):
        """TEST 6: competi-\\ntion -> Should become competition."""
        text = "competi-\ntion"
        repaired = repair_line_break_hyphenation(text)
        self.assertEqual(repaired, "competition")

    def test_07_softwareand_services_safe_repair(self):
        """
        TEST 7: softwareand services
        Should NOT be blindly split unless high confidence connector evidence exists.
        """
        text = "softwareand services"
        repaired = repair_joined_words(text)
        # Decomposes with high confidence into 'software and services'
        self.assertEqual(repaired, "software and services")

    def test_08_company_never_becomes_comp_any(self):
        """TEST 8: Company -> Must NEVER become Comp any."""
        text = "Company"
        repaired = repair_joined_words(text)
        self.assertEqual(repaired, "Company")
        self.assertNotIn("Comp any", repaired)

    def test_09_patents_never_becomes_pa_tents(self):
        """TEST 9: patents -> Must NEVER become pa tents."""
        text = "patents"
        repaired = repair_joined_words(text)
        self.assertEqual(repaired, "patents")
        self.assertNotIn("pa tents", repaired)

    def test_10_repeated_header_vs_financial_data(self):
        """
        TEST 10: Repeated header 'Apple Inc. | 2023 Form 10-K | N' can be removed
        if satisfying criteria, but 2021, 2022, 2023, $ must never be removed.
        """
        # Numeric / financial lines must never be classified as furniture
        self.assertTrue(is_numeric_or_financial_line("2021"))
        self.assertTrue(is_numeric_or_financial_line("2022"))
        self.assertTrue(is_numeric_or_financial_line("2023"))
        self.assertTrue(is_numeric_or_financial_line("$"))
        self.assertTrue(is_numeric_or_financial_line("150,888"))
        self.assertTrue(is_numeric_or_financial_line("5%"))

        # Build mock 10 pages where footer repeats and table has repeated years and $
        pages = []
        for i in range(1, 11):
            pages.append({
                "page": i,
                "text": f"Annual Financial Report\nNet Sales\n$\n2021\n2022\n2023\n100,000\nApple Inc. | 2023 Form 10-K | {i}"
            })

        detection = detect_repeated_lines(pages, threshold_pct=0.5, min_count=3, scan_lines=2)
        bottom_patterns = detection["bottom_patterns"]

        # The textual footer pattern is detected
        self.assertIn("Apple Inc. | 2023 Form 10-K", bottom_patterns)

        # None of the numeric/currency lines are in detected patterns
        self.assertNotIn("2021", bottom_patterns)
        self.assertNotIn("2022", bottom_patterns)
        self.assertNotIn("2023", bottom_patterns)
        self.assertNotIn("$", bottom_patterns)

        # Clean page 5
        p5_cleaned, removed = clean_page(pages[4]["text"], repeated_patterns=detection, scan_lines=2)
        self.assertNotIn("Apple Inc. | 2023 Form 10-K | 5", p5_cleaned)
        self.assertIn("$", p5_cleaned)
        self.assertIn("2021", p5_cleaned)
        self.assertIn("2022", p5_cleaned)
        self.assertIn("2023", p5_cleaned)
        self.assertIn("100,000", p5_cleaned)

    def test_11_brand_names_protected(self):
        """Brand names with camelCase (iPhone, iPad, eCommerce) must never be split."""
        text = "The Company designs and sells iPhone, iPad, and eCommerce services."
        cleaned, _ = clean_page(text)
        self.assertIn("iPhone", cleaned)
        self.assertIn("iPad", cleaned)
        self.assertIn("eCommerce", cleaned)
        self.assertNotIn("i Phone", cleaned)
        self.assertNotIn("i Pad", cleaned)
        self.assertNotIn("e Commerce", cleaned)

    def test_12_valid_vocabulary_invariance(self):
        """All user-specified valid vocabulary words must never be split."""
        valid_words = [
            "resources", "services", "products", "competition",
            "production", "applications", "Company", "patents"
        ]
        for word in valid_words:
            repaired = repair_joined_words(word)
            self.assertEqual(repaired, word, f"Word '{word}' was incorrectly altered to '{repaired}'")

    def test_13_compound_words_hyphen_preservation(self):
        """Compound words broken at line breaks should preserve hyphens."""
        compounds = [
            ("third-\nparty", "third-party"),
            ("cost-\neffective", "cost-effective")
        ]
        for raw, expected in compounds:
            repaired = repair_line_break_hyphenation(raw)
            self.assertEqual(repaired, expected)

    def test_14_table_row_and_negative_parentheses(self):
        """Preserve accounting parentheses like (765) and (1,511) in financial statements."""
        text = "Change in foreign currency translation, net of tax\n(765)\n(1,511)\n501"
        cleaned, _ = clean_page(text)
        tokens = extract_financial_tokens(cleaned)
        self.assertIn("(765)", tokens)
        self.assertIn("(1,511)", tokens)
        self.assertIn("501", tokens)

    def test_15_financial_validation_report_accuracy(self):
        """Validation report accurately confirms 0 content tokens lost."""
        raw_pages = [{"page": 1, "text": "Net income: $96,995 in 2023.\nApple Inc. | 2023 Form 10-K | 1"}]
        rep_pats = {"bottom_patterns": {"Apple Inc. | 2023 Form 10-K"}, "top_patterns": set()}
        cleaned_text, rem_lines = clean_page(raw_pages[0]["text"], repeated_patterns=rep_pats, scan_lines=2)
        cleaned_pages = [{"page": 1, "text": cleaned_text}]

        report = validate_financial_tokens(raw_pages, cleaned_pages, furniture_removed_lines=rem_lines)
        self.assertTrue(report["is_valid"])
        self.assertEqual(report["content_tokens_lost"], 0)
        self.assertEqual(report["content_tokens_modified"], 0)
        self.assertEqual(report["furniture_tokens_total"], 3)  # '2023', '10' (from 10-K), and '1' in footer


if __name__ == "__main__":
    unittest.main()
