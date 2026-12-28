"""Typed errors raised by the evaluation harness."""

from __future__ import annotations


class EvalHarnessError(Exception):
    """Base error for harness failures."""


class ValidationError(EvalHarnessError):
    """Raised when inputs, metrics, or schemas are invalid."""


class DataError(EvalHarnessError):
    """Raised when datasets cannot be loaded or joined."""
