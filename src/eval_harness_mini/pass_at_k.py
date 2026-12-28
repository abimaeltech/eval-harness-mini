"""Unbiased pass@k estimator from Chen et al., 2021 (HumanEval)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

from eval_harness_mini.errors import ValidationError


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} must be an integer, got {type(value).__name__}")
    return value


def pass_at_k(n: int, c: int, k: int) -> float:
    """Return the unbiased pass@k estimate ``1 - comb(n - c, k) / comb(n, k)``.

    Parameters
    ----------
    n:
        Total number of generated samples for a task. Must be >= 1.
    c:
        Number of correct samples. Must satisfy ``0 <= c <= n``.
    k:
        Number of samples drawn. Must satisfy ``1 <= k <= n``.

    Edge cases
    ----------
    * If ``n - c < k``, every k-subset contains at least one correct sample, so
      the estimator is ``1.0``. ``math.comb(n - c, k)`` is ``0`` in this case.
    * ``k > n``, ``k < 1``, ``n < 1``, or ``c`` outside ``[0, n]`` raise
      :class:`ValidationError`.
    """

    n = _require_int("n", n)
    c = _require_int("c", c)
    k = _require_int("k", k)

    if n < 1:
        raise ValidationError(f"n must be >= 1, got {n}")
    if k < 1:
        raise ValidationError(f"k must be >= 1, got {k}")
    if c < 0 or c > n:
        raise ValidationError(f"c must satisfy 0 <= c <= n, got c={c}, n={n}")
    if k > n:
        raise ValidationError(f"k cannot exceed n, got k={k}, n={n}")

    # math.comb(n - c, k) == 0 when n - c < k, which yields pass@k == 1.0.
    numerator = math.comb(n - c, k)
    denominator = math.comb(n, k)
    return 1.0 - (numerator / denominator)


def pass_at_k_from_correctness(correct: Sequence[bool], k: int) -> float:
    """Compute pass@k from a sequence of per-sample correctness flags."""

    if not isinstance(correct, Sequence) or isinstance(correct, (str, bytes)):
        raise ValidationError("correct must be a sequence of booleans")
    if len(correct) == 0:
        raise ValidationError("correct must contain at least one sample")
    flags: list[bool] = []
    for index, flag in enumerate(correct):
        if not isinstance(flag, bool):
            raise ValidationError(f"correct[{index}] must be a boolean")
        flags.append(flag)
    n = len(flags)
    c = int(sum(flags))
    return pass_at_k(n, c, k)


def batch_pass_at_k(
    n_values: Iterable[int],
    c_values: Iterable[int],
    k: int,
) -> np.ndarray:
    """Vectorized pass@k over aligned ``n`` and ``c`` arrays for a shared ``k``."""

    n_arr = np.asarray(list(n_values), dtype=np.int64)
    c_arr = np.asarray(list(c_values), dtype=np.int64)
    if n_arr.shape != c_arr.shape:
        raise ValidationError("n_values and c_values must have the same length")
    scores = np.empty(n_arr.shape[0], dtype=np.float64)
    for i, (n, c) in enumerate(zip(n_arr.tolist(), c_arr.tolist(), strict=True)):
        scores[i] = pass_at_k(int(n), int(c), k)
    return scores


def mean_pass_at_k(
    n_values: Iterable[int],
    c_values: Iterable[int],
    k: int,
) -> float:
    """Mean unbiased pass@k across tasks."""

    scores = batch_pass_at_k(n_values, c_values, k)
    if scores.size == 0:
        raise ValidationError("cannot average pass@k over an empty task list")
    return float(np.mean(scores))
