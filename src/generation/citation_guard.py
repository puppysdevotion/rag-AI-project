"""Strict post-generation validation for evidence-bound inline citations."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, List


INLINE_CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class CitationValidationResult:
    valid: bool
    reason_code: str
    inline_indices: List[int]
    structured_indices: List[int]
    invalid_inline_indices: List[int]
    invalid_structured_indices: List[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def validate_inline_citations(
    answer: str,
    *,
    max_index: int,
    structured_citations: Any,
    allow_empty_structured_fallback: bool = False,
) -> CitationValidationResult:
    """Validate that inline [n] markers and the structured citations agree.

    Rules:
    1. The answer must contain at least one inline citation.
    2. Every inline and structured citation must be an integer in [1, max_index].
    3. Inline and structured citation sets must be identical.

    ``allow_empty_structured_fallback`` is used for legacy non-JSON responses,
    where the inline markers are the only available citation representation.
    """

    inline_raw = [int(value) for value in INLINE_CITATION_RE.findall(answer)]
    inline_unique = list(dict.fromkeys(inline_raw))
    invalid_inline = [value for value in inline_unique if not 1 <= value <= max_index]

    structured_raw = structured_citations if isinstance(structured_citations, list) else []
    structured_unique: List[int] = []
    invalid_structured: List[int] = []
    for value in structured_raw:
        parsed = _as_int(value)
        if parsed is None or not 1 <= parsed <= max_index:
            invalid_structured.append(parsed if parsed is not None else -1)
        elif parsed not in structured_unique:
            structured_unique.append(parsed)

    if allow_empty_structured_fallback and not structured_raw:
        structured_unique = [value for value in inline_unique if 1 <= value <= max_index]

    if invalid_inline:
        return CitationValidationResult(
            False,
            "invalid_inline_citation",
            inline_unique,
            structured_unique,
            invalid_inline,
            invalid_structured,
        )
    if not inline_unique:
        return CitationValidationResult(
            False,
            "missing_inline_citation",
            inline_unique,
            structured_unique,
            invalid_inline,
            invalid_structured,
        )
    if invalid_structured:
        return CitationValidationResult(
            False,
            "invalid_structured_citation",
            inline_unique,
            structured_unique,
            invalid_inline,
            invalid_structured,
        )
    if set(inline_unique) != set(structured_unique):
        return CitationValidationResult(
            False,
            "citation_mismatch",
            inline_unique,
            structured_unique,
            invalid_inline,
            invalid_structured,
        )
    return CitationValidationResult(
        True,
        "valid",
        inline_unique,
        structured_unique,
        invalid_inline,
        invalid_structured,
    )
