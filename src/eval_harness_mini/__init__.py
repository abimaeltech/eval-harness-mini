"""Deterministic checkpoint evaluation harness."""

from eval_harness_mini.compare import compare_reports
from eval_harness_mini.errors import DataError, EvalHarnessError, ValidationError
from eval_harness_mini.evaluate import evaluate_record
from eval_harness_mini.exact_match import exact_match
from eval_harness_mini.json_schema import evaluate_json_schema, validate_against_schema
from eval_harness_mini.normalize import NormalizeConfig, normalize_text
from eval_harness_mini.pass_at_k import mean_pass_at_k, pass_at_k, pass_at_k_from_correctness
from eval_harness_mini.regex_eval import evaluate_regex
from eval_harness_mini.runner import CallableAdapter, load_adapter, run_evaluation

__all__ = [
    "CallableAdapter",
    "DataError",
    "EvalHarnessError",
    "NormalizeConfig",
    "ValidationError",
    "compare_reports",
    "evaluate_json_schema",
    "evaluate_record",
    "evaluate_regex",
    "exact_match",
    "load_adapter",
    "mean_pass_at_k",
    "normalize_text",
    "pass_at_k",
    "pass_at_k_from_correctness",
    "run_evaluation",
    "validate_against_schema",
]

__version__ = "0.1.0"
