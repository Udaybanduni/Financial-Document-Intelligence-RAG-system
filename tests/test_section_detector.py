import os
import sys
import unittest

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
src_dir = os.path.join(repo_root, "src")
for p in (repo_root, src_dir):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src.preprocessing.section_detector import detect_note, detect_item_section, assign_sections
except ImportError:
    from preprocessing.section_detector import detect_note, detect_item_section, assign_sections


class TestSectionDetector(unittest.TestCase):

    def test_01_apple_style_en_dash_note(self):
        """Apple style: Note 1 – Summary of Significant Accounting Policies (en-dash)"""
        text = "Some intro\nNote 1 – Summary of Significant Accounting Policies\nBody content..."
        note = detect_note(text)
        self.assertEqual(note, "Note 1 - Summary of Significant Accounting Policies")

    def test_02_microsoft_style_em_dash_note(self):
        """Microsoft style: NOTE 1 — ACCOUNTING POLICIES (em-dash)"""
        text = "\nNOTE 1 — ACCOUNTING POLICIES\nDetails about policies..."
        note = detect_note(text)
        self.assertEqual(note, "Note 1 - ACCOUNTING POLICIES")

    def test_03_amazon_style_em_dash_note(self):
        """Amazon style: Note 1 — DESCRIPTION OF BUSINESS... (em-dash)"""
        text = "Note 1 — DESCRIPTION OF BUSINESS\nOperations details..."
        note = detect_note(text)
        self.assertEqual(note, "Note 1 - DESCRIPTION OF BUSINESS")

    def test_04_ignore_mid_sentence_cross_reference(self):
        """Narrative cross-reference 'See Note 5 – Derivatives for further information' must NOT be detected as a Note heading"""
        text = "Operating results were affected. See Note 5 – Derivatives for further information on swaps."
        note = detect_note(text)
        self.assertIsNone(note)

    def test_05_item_section_detection(self):
        """Standard SEC Items are detected correctly"""
        self.assertEqual(detect_item_section("Item 1. Business overview"), "Business")
        self.assertEqual(detect_item_section("Item 1A. Risk Factors details"), "Risk Factors")
        self.assertEqual(detect_item_section("Item 8. Financial Statements and Supplementary Data"), "Financial Statements")


if __name__ == "__main__":
    unittest.main()
