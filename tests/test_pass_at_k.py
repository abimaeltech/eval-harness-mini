"""Behavioral tests for the unbiased pass@k estimator."""

from __future__ import annotations

import math

import numpy as np
import pytest

from eval_harness_mini.errors import ValidationError
from eval_harness_mini.pass_at_k import (
    batch_pass_at_k,
    mean_pass_at_k,
    pass_at_k,
    pass_at_k_from_correctness,
)


def _reference(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


@pytest.mark.parametrize(
    ("n", "c", "k"),
    [
        (5, 0, 1),
        (5, 5, 1),
        (5, 2, 1),
        (5, 2, 2),
        (5, 2, 5),
        (10, 3, 1),
        (10, 3, 5),
        (10, 3, 10),
        (1, 0, 1),
        (1, 1, 1),
        (20, 1, 10),
        (8, 7, 3),
    ],
)
def test_pass_at_k_matches_unbiased_estimator(n: int, c: int, k: int) -> None:
    assert pass_at_k(n, c, k) == pytest.approx(_reference(n, c, k))


def test_pass_at_k_zero_correct_is_zero() -> None:
    assert pass_at_k(7, 0, 3) == 0.0


def test_pass_at_k_all_correct_is_one() -> None:
    assert pass_at_k(7, 7, 4) == 1.0


def test_pass_at_k_when_incorrect_samples_fewer_than_k() -> None:
    # n - c = 2, k = 3 => every 3-subset includes a correct sample.
    assert pass_at_k(6, 4, 3) == 1.0
    assert math.comb(6 - 4, 3) == 0


def test_pass_at_k_known_humaneval_value() -> None:
    # 1 - comb(7, 1) / comb(10, 1) = 1 - 7/10 = 0.3
    assert pass_at_k(10, 3, 1) == pytest.approx(0.3)
    # 1 - comb(7, 5) / comb(10, 5) = 1 - 21/252 = 0.9166...
    assert pass_at_k(10, 3, 5) == pytest.approx(1.0 - 21 / 252)


@pytest.mark.parametrize(
    ("n", "c", "k"),
    [
        (0, 0, 1),
        (5, 1, 0),
        (5, 1, 6),
        (5, -1, 1),
        (5, 6, 1),
        (-3, 0, 1),
        (5, 1, -2),
    ],
)
def test_pass_at_k_rejects_invalid_arguments(n: int, c: int, k: int) -> None:
    with pytest.raises(ValidationError):
        pass_at_k(n, c, k)


def test_pass_at_k_rejects_non_integers() -> None:
    with pytest.raises(ValidationError):
        pass_at_k(5, 1, 1.5)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        pass_at_k(True, 1, 1)  # type: ignore[arg-type]


def test_pass_at_k_from_correctness_counts_true_flags() -> None:
    flags = [True, False, True, False, True]
    assert pass_at_k_from_correctness(flags, 1) == pytest.approx(pass_at_k(5, 3, 1))
    assert pass_at_k_from_correctness(flags, 2) == pytest.approx(pass_at_k(5, 3, 2))


def test_pass_at_k_from_correctness_rejects_empty_and_non_bool() -> None:
    with pytest.raises(ValidationError):
        pass_at_k_from_correctness([], 1)
    with pytest.raises(ValidationError):
        pass_at_k_from_correctness([True, 1], 1)  # type: ignore[list-item]


def test_batch_and_mean_pass_at_k() -> None:
    n_values = [5, 5, 10]
    c_values = [1, 5, 3]
    scores = batch_pass_at_k(n_values, c_values, 1)
    expected = np.array([pass_at_k(5, 1, 1), pass_at_k(5, 5, 1), pass_at_k(10, 3, 1)])
    np.testing.assert_allclose(scores, expected)
    assert mean_pass_at_k(n_values, c_values, 1) == pytest.approx(float(np.mean(expected)))


def test_batch_pass_at_k_length_mismatch() -> None:
    with pytest.raises(ValidationError):
        batch_pass_at_k([5, 5], [1], 1)
