"""Dispatch a joined task record to the matching evaluator."""

from __future__ import annotations

from typing import Any

from eval_harness_mini.errors import ValidationError
from eval_harness_mini.exact_match import exact_match
from eval_harness_mini.json_schema import evaluate_json_schema
from eval_harness_mini.pass_at_k import pass_at_k, pass_at_k_from_correctness
from eval_harness_mini.regex_eval import evaluate_regex

SUPPORTED_EVALUATORS = ("exact_match", "pass_at_k", "regex", "json_schema")


def _require_id(record: dict[str, Any]) -> str:
    task_id = record.get("id")
    if not isinstance(task_id, str) or not task_id:
        raise ValidationError("each task must include a non-empty string id")
    return task_id


def _sample_correctness(record: dict[str, Any], sample: Any) -> bool:
    sample_evaluator = record.get("sample_evaluator", "exact_match")
    if sample_evaluator == "exact_match":
        if "reference" not in record:
            raise ValidationError(
                f"task {record['id']!r}: pass_at_k samples require a reference "
                "when sample_evaluator is exact_match"
            )
        result = exact_match(sample, record["reference"], normalize=record.get("normalize"))
        return bool(result["passed"])
    if sample_evaluator == "regex":
        if "pattern" not in record:
            raise ValidationError(f"task {record['id']!r}: regex sample_evaluator requires pattern")
        result = evaluate_regex(
            sample,
            record["pattern"],
            mode=record.get("mode", "search"),
            flags=record.get("flags"),
            group=record.get("group"),
            expected=record.get("expected"),
            normalize=record.get("normalize"),
        )
        return bool(result["passed"])
    if sample_evaluator == "json_schema":
        if "schema" not in record:
            raise ValidationError(
                f"task {record['id']!r}: json_schema sample_evaluator requires schema"
            )
        result = evaluate_json_schema(sample, record["schema"])
        return bool(result["passed"])
    raise ValidationError(
        f"task {record['id']!r}: unsupported sample_evaluator {sample_evaluator!r}"
    )


def evaluate_pass_at_k_task(record: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a pass@k task from samples, correctness flags, or n/c counts."""

    if "k" not in record:
        raise ValidationError(f"task {record['id']!r}: pass_at_k requires integer k")
    k = record["k"]

    sample_results: list[dict[str, Any]] | None = None
    if "samples" in record:
        samples = record["samples"]
        if not isinstance(samples, list) or not samples:
            raise ValidationError(f"task {record['id']!r}: samples must be a non-empty list")
        correctness: list[bool] = []
        sample_results = []
        for index, sample in enumerate(samples):
            passed = _sample_correctness(record, sample)
            correctness.append(passed)
            sample_results.append({"index": index, "passed": passed, "sample": sample})
        n = len(correctness)
        c = int(sum(correctness))
        score = pass_at_k_from_correctness(correctness, k)
    elif "correct" in record:
        correct = record["correct"]
        if not isinstance(correct, list):
            raise ValidationError(f"task {record['id']!r}: correct must be a list of booleans")
        n = len(correct)
        c = int(sum(1 for flag in correct if flag is True))
        if any(not isinstance(flag, bool) for flag in correct):
            raise ValidationError(f"task {record['id']!r}: correct must be a list of booleans")
        score = pass_at_k_from_correctness(correct, k)
    elif "n" in record and "c" in record:
        n = record["n"]
        c = record["c"]
        score = pass_at_k(n, c, k)
    else:
        raise ValidationError(
            f"task {record['id']!r}: pass_at_k requires samples, correct flags, or n and c"
        )

    passed = c > 0
    details: dict[str, Any] = {
        "evaluator": "pass_at_k",
        "score": score,
        "passed": passed,
        "n": n,
        "c": c,
        "k": k,
    }
    if sample_results is not None:
        details["samples"] = sample_results
    return details


def evaluate_record(record: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one joined task/prediction record and return a scored result."""

    task_id = _require_id(record)
    evaluator = record.get("evaluator")
    if evaluator not in SUPPORTED_EVALUATORS:
        raise ValidationError(
            f"task {task_id!r}: evaluator must be one of {list(SUPPORTED_EVALUATORS)}"
        )

    if evaluator == "exact_match":
        if "prediction" not in record:
            raise ValidationError(f"task {task_id!r}: exact_match requires prediction")
        result = exact_match(
            record["prediction"],
            record.get("reference"),
            normalize=record.get("normalize"),
        )
    elif evaluator == "regex":
        if "prediction" not in record:
            raise ValidationError(f"task {task_id!r}: regex requires prediction")
        if "pattern" not in record:
            raise ValidationError(f"task {task_id!r}: regex requires pattern")
        result = evaluate_regex(
            record["prediction"],
            record["pattern"],
            mode=record.get("mode", "search"),
            flags=record.get("flags"),
            group=record.get("group"),
            expected=record.get("expected"),
            normalize=record.get("normalize"),
        )
    elif evaluator == "json_schema":
        if "prediction" not in record:
            raise ValidationError(f"task {task_id!r}: json_schema requires prediction")
        if "schema" not in record:
            raise ValidationError(f"task {task_id!r}: json_schema requires schema")
        result = evaluate_json_schema(record["prediction"], record["schema"])
    else:
        result = evaluate_pass_at_k_task(record)

    return {
        "id": task_id,
        "evaluator": evaluator,
        "score": float(result["score"]),
        "passed": bool(result["passed"]),
        "details": result,
    }
