from __future__ import annotations

import unittest

from src.generation.citation_guard import validate_inline_citations


class CitationGuardTests(unittest.TestCase):
    def test_valid_inline_and_structured_citations_pass(self) -> None:
        result = validate_inline_citations(
            "硕博国家奖学金标准不同[1][2]。",
            max_index=4,
            structured_citations=[1, 2],
        )
        self.assertTrue(result.valid)
        self.assertEqual(result.reason_code, "valid")

    def test_out_of_range_inline_marker_is_not_hidden_by_a_valid_marker(self) -> None:
        result = validate_inline_citations(
            "结论有据[1]，另有一个伪造编号[9]。",
            max_index=4,
            structured_citations=[1],
        )
        self.assertFalse(result.valid)
        self.assertEqual(result.reason_code, "invalid_inline_citation")
        self.assertEqual(result.invalid_inline_indices, [9])

    def test_missing_inline_marker_does_not_pass_via_structured_field(self) -> None:
        result = validate_inline_citations(
            "正文没有行内编号。",
            max_index=4,
            structured_citations=[1],
        )
        self.assertFalse(result.valid)
        self.assertEqual(result.reason_code, "missing_inline_citation")

    def test_inline_and_structured_sets_must_match(self) -> None:
        result = validate_inline_citations(
            "正文引用了第二段证据[2]。",
            max_index=4,
            structured_citations=[1],
        )
        self.assertFalse(result.valid)
        self.assertEqual(result.reason_code, "citation_mismatch")

    def test_invalid_structured_citation_is_rejected(self) -> None:
        result = validate_inline_citations(
            "正文引用了证据[1]。",
            max_index=4,
            structured_citations=[1, 7],
        )
        self.assertFalse(result.valid)
        self.assertEqual(result.reason_code, "invalid_structured_citation")
        self.assertEqual(result.invalid_structured_indices, [7])

    def test_non_json_inline_fallback_is_allowed_when_requested(self) -> None:
        result = validate_inline_citations(
            "该结论由证据支持[2]。",
            max_index=4,
            structured_citations=[],
            allow_empty_structured_fallback=True,
        )
        self.assertTrue(result.valid)
        self.assertEqual(result.structured_indices, [2])

    def test_boolean_is_not_treated_as_an_integer_citation(self) -> None:
        result = validate_inline_citations(
            "正文引用证据[1]。",
            max_index=4,
            structured_citations=[True],
        )
        self.assertFalse(result.valid)
        self.assertEqual(result.reason_code, "invalid_structured_citation")

    def test_duplicate_inline_markers_are_deduplicated(self) -> None:
        result = validate_inline_citations(
            "结论一[1]，结论二[1]。",
            max_index=4,
            structured_citations=[1],
        )
        self.assertTrue(result.valid)
        self.assertEqual(result.inline_indices, [1])


if __name__ == "__main__":
    unittest.main()
