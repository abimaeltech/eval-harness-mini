"""Behavioral tests for exact-match normalization."""

from __future__ import annotations

import pytest

from eval_harness_mini.errors import ValidationError
from eval_harness_mini.exact_match import exact_match
from eval_harness_mini.normalize import NormalizeConfig, normalize_text


def test_exact_match_identical_strings() -> None:
    result = exact_match("Paris", "Paris")
    assert result["passed"] is True
    assert result["score"] == 1.0


def test_strip_is_enabled_by_default() -> None:
    result = exact_match("  Paris  ", "Paris")
    assert result["passed"] is True
    assert result["normalized_prediction"] == "Paris"


def test_lowercase_normalization() -> None:
    result = exact_match("PARIS", "Paris", normalize={"lowercase": True})
    assert result["passed"] is True
    mismatch = exact_match("PARIS", "Paris")
    assert mismatch["passed"] is False


def test_whitespace_normalization() -> None:
    result = exact_match(
        "New    York\nCity",
        "New York City",
        normalize={"collapse_whitespace": True, "strip": True},
    )
    assert result["passed"] is True
    assert result["normalized_prediction"] == "New York City"


def test_punctuation_removal() -> None:
    result = exact_match(
        "Paris!",
        "Paris",
        normalize={"remove_punctuation": True, "strip": True},
    )
    assert result["passed"] is True
    assert result["normalized_prediction"] == "Paris"


def test_combined_normalization() -> None:
    result = exact_match(
        "  Hello,   WORLD!! ",
        "hello world",
        normalize={
            "strip": True,
            "lowercase": True,
            "collapse_whitespace": True,
            "remove_punctuation": True,
        },
    )
    assert result["passed"] is True


def test_mismatch_after_normalization() -> None:
    result = exact_match("Lyon", "Paris", normalize={"lowercase": True})
    assert result["passed"] is False
    assert result["score"] == 0.0


def test_normalize_text_rejects_null() -> None:
    with pytest.raises(ValidationError):
        normalize_text(None)


def test_unknown_normalize_flag() -> None:
    with pytest.raises(ValidationError):
        NormalizeConfig.from_mapping({"stem": True})


def test_exact_match_requires_values() -> None:
    with pytest.raises(ValidationError):
        exact_match(None, "Paris")
    with pytest.raises(ValidationError):
        exact_match("Paris", None)
