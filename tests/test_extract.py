"""Tests for answer extraction and scoring. Run: python -m unittest discover tests"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from extract import extract_answer, normalize_answer, score_prediction


class TestExtractAnswer(unittest.TestCase):
    def test_final_marker_wins(self):
        text = "Step one.\n#### 42\nSome trailing note.\n#### 72"
        self.assertEqual(extract_answer(text), "72")

    def test_missing_marker(self):
        self.assertIsNone(extract_answer("The answer is 72."))

    def test_empty_after_marker(self):
        self.assertIsNone(extract_answer("Work shown.\n####   "))

    def test_none_input(self):
        self.assertIsNone(extract_answer(None))

    def test_strips_whitespace(self):
        self.assertEqual(extract_answer("####   72  \n"), "72")


class TestNormalizeAnswer(unittest.TestCase):
    def test_plain_int(self):
        self.assertEqual(str(normalize_answer("72")), "72")

    def test_decimal_and_int_equal(self):
        self.assertEqual(normalize_answer("72.0"), normalize_answer("72"))

    def test_dollar_and_commas(self):
        self.assertEqual(normalize_answer("$1,200"), normalize_answer("1200"))

    def test_non_numeric(self):
        self.assertIsNone(normalize_answer("seventy two"))
        self.assertIsNone(normalize_answer("72 apples"))
        self.assertIsNone(normalize_answer(""))

    def test_none_input(self):
        self.assertIsNone(normalize_answer(None))


class TestScorePrediction(unittest.TestCase):
    def test_correct(self):
        result = score_prediction("Reasoning here.\n#### 72", "Work.\n#### 72")
        self.assertTrue(result["correct"])
        self.assertFalse(result["extraction_failed"])

    def test_wrong_value(self):
        result = score_prediction("#### 71", "#### 72")
        self.assertFalse(result["correct"])

    def test_format_variants_match(self):
        result = score_prediction("#### $72.0", "#### 72")
        self.assertTrue(result["correct"])

    def test_trailing_punctuation_matches(self):
        for raw in ("#### 72.", "#### 72!", "#### 72?"):
            result = score_prediction(raw, "#### 72")
            self.assertTrue(result["correct"], raw)

    def test_leading_plus_and_parens_match(self):
        for raw in ("#### +72", "#### (72)"):
            result = score_prediction(raw, "#### 72")
            self.assertTrue(result["correct"], raw)

    def test_combined_forms_match(self):
        for raw in ("#### (72.)", "#### 72.)", "#### $+72", "#### ($72)"):
            result = score_prediction(raw, "#### 72")
            self.assertTrue(result["correct"], raw)

    def test_internal_space_rejected(self):
        result = score_prediction("#### 7 2", "#### 72")
        self.assertFalse(result["correct"])

    def test_bad_separators_rejected(self):
        # "7,2" is not a thousands group; "7$2" has a stray $.
        for raw in ("#### 7,2", "#### 7$2"):
            result = score_prediction(raw, "#### 72")
            self.assertFalse(result["correct"], raw)

    def test_thousands_comma_matches(self):
        result = score_prediction("#### 1,200", "#### 1200")
        self.assertTrue(result["correct"])

    def test_missing_marker_fails(self):
        result = score_prediction("The answer is 72.", "#### 72")
        self.assertFalse(result["correct"])
        self.assertTrue(result["extraction_failed"])

    def test_no_substring_match(self):
        # "172" must not match gold "72".
        result = score_prediction("#### 172", "#### 72")
        self.assertFalse(result["correct"])


if __name__ == "__main__":
    unittest.main()
