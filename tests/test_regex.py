"""Behavioral tests for the regex evaluator."""

from __future__ import annotations

import re

import pytest

from eval_harness_mini.errors import ValidationError
from eval_harness_mini.regex_eval import evaluate_regex, parse_regex_flags


def test_search_finds_substring() -> None:
    result = evaluate_regex("order 2026-03-14 confirmed", r"\d{4}-\d{2}-\d{2}", mode="search")
    assert result["passed"] is True
    assert result["extracted"] == "2026-03-14"


def test_fullmatch_requires_entire_string() -> None:
    pattern = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    assert evaluate_regex("user@example.com", pattern, mode="fullmatch")["passed"] is True
    assert evaluate_regex("user@example.com extra", pattern, mode="fullmatch")["passed"] is False
    assert evaluate_regex("user@example.com extra", pattern, mode="search")["passed"] is True


def test_ignorecase_flag() -> None:
    result = evaluate_regex(
        "ABC-123",
        r"abc-\d+",
        mode="fullmatch",
        flags=["IGNORECASE"],
    )
    assert result["passed"] is True
    assert result["flags"] == int(re.IGNORECASE)


def test_capture_group_extraction_and_expected_value() -> None:
    result = evaluate_regex(
        "Release date: 2026-03-14 (UTC)",
        r"Release date:\s+(\d{4}-\d{2}-\d{2})",
        mode="search",
        group=1,
        expected="2026-03-14",
    )
    assert result["passed"] is True
    assert result["extracted"] == "2026-03-14"


def test_named_capture_group() -> None:
    result = evaluate_regex(
        "sku=ZX-19",
        r"sku=(?P<code>[A-Z]+-\d+)",
        group="code",
        expected="ZX-19",
    )
    assert result["extracted"] == "ZX-19"
    assert result["passed"] is True


def test_expected_mismatch_fails() -> None:
    result = evaluate_regex(
        "Release date: 2026-03-15",
        r"(\d{4}-\d{2}-\d{2})",
        group=1,
        expected="2026-03-14",
    )
    assert result["passed"] is False
    assert result["score"] == 0.0


def test_no_match_fails() -> None:
    result = evaluate_regex("no date here", r"\d{4}-\d{2}-\d{2}")
    assert result["passed"] is False
    assert result["extracted"] is None


def test_invalid_pattern_and_mode() -> None:
    with pytest.raises(ValidationError):
        evaluate_regex("abc", r"(")
    with pytest.raises(ValidationError):
        evaluate_regex("abc", r"abc", mode="match")
    with pytest.raises(ValidationError):
        parse_regex_flags(["NOT_A_FLAG"])


def test_missing_capture_group() -> None:
    with pytest.raises(ValidationError):
        evaluate_regex("abc", r"(a)(b)(c)", mode="fullmatch", group=4)
