"""Deterministic evaluation runner and aggregate reporting."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from eval_harness_mini.errors import DataError, ValidationError
from eval_harness_mini.evaluate import SUPPORTED_EVALUATORS, evaluate_record
from eval_harness_mini.io import join_tasks_and_predictions, load_records, write_json

HARNESS_NAME = "eval-harness-mini"
HARNESS_VERSION = "0.1.0"


class CheckpointAdapter(Protocol):
    """Produces a prediction payload for a task."""

    name: str

    def predict(self, task: Mapping[str, Any]) -> Any:
        """Return a prediction value or a prediction record fragment."""


class CallableAdapter:
    """Wrap a plain callable as a checkpoint adapter."""

    def __init__(self, name: str, fn: Callable[[Mapping[str, Any]], Any]) -> None:
        self.name = name
        self._fn = fn

    def predict(self, task: Mapping[str, Any]) -> Any:
        return self._fn(task)


def load_adapter(spec: str, *, name: str | None = None) -> CallableAdapter:
    """Load ``module:function`` and wrap it as a checkpoint adapter."""

    if ":" not in spec:
        raise ValidationError("adapter must be specified as module:function")
    module_name, func_name = spec.split(":", 1)
    if not module_name or not func_name:
        raise ValidationError("adapter must be specified as module:function")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ValidationError(f"could not import adapter module {module_name!r}") from exc
    try:
        fn = getattr(module, func_name)
    except AttributeError as exc:
        raise ValidationError(f"adapter function {func_name!r} not found on {module_name}") from exc
    if not callable(fn):
        raise ValidationError(f"adapter {spec!r} is not callable")
    return CallableAdapter(name or spec, fn)


def _prediction_fragment(value: Any) -> dict[str, Any]:
    if isinstance(value, dict) and any(
        key in value for key in ("prediction", "samples", "correct", "n", "c")
    ):
        fragment = dict(value)
        fragment.pop("id", None)
        return fragment
    return {"prediction": value}


def materialize_records(
    tasks: Sequence[Mapping[str, Any]],
    *,
    predictions: Sequence[Mapping[str, Any]] | None = None,
    adapter: CheckpointAdapter | None = None,
) -> list[dict[str, Any]]:
    """Build joined evaluation records from predictions or a checkpoint adapter."""

    task_list = [dict(task) for task in tasks]
    if predictions is not None and adapter is not None:
        raise ValidationError("provide either predictions or an adapter, not both")
    if predictions is None and adapter is None:
        # Combined records already contain predictions.
        return [dict(task) for task in sorted(task_list, key=lambda item: str(item.get("id", "")))]
    if predictions is not None:
        return join_tasks_and_predictions(task_list, [dict(item) for item in predictions])

    assert adapter is not None
    joined: list[dict[str, Any]] = []
    for task in sorted(task_list, key=lambda item: str(item.get("id", ""))):
        if "id" not in task:
            raise DataError("each task must include an id")
        merged = dict(task)
        merged.update(_prediction_fragment(adapter.predict(task)))
        joined.append(merged)
    return joined


def _aggregate_metrics(task_results: list[dict[str, Any]]) -> dict[str, float]:
    scores = np.asarray([item["score"] for item in task_results], dtype=np.float64)
    metrics: dict[str, float] = {"overall": float(np.mean(scores))}
    for evaluator in SUPPORTED_EVALUATORS:
        subset = [item["score"] for item in task_results if item["evaluator"] == evaluator]
        if subset:
            metrics[evaluator] = float(np.mean(np.asarray(subset, dtype=np.float64)))
    pass_rate = np.asarray(
        [1.0 if item["passed"] else 0.0 for item in task_results], dtype=np.float64
    )
    metrics["pass_rate"] = float(np.mean(pass_rate))
    return dict(sorted(metrics.items()))


def run_evaluation(
    tasks: Sequence[Mapping[str, Any]],
    *,
    predictions: Sequence[Mapping[str, Any]] | None = None,
    adapter: CheckpointAdapter | None = None,
    checkpoint: str = "checkpoint",
) -> dict[str, Any]:
    """Evaluate tasks deterministically and return a report dictionary."""

    if not checkpoint:
        raise ValidationError("checkpoint name must be a non-empty string")
    records = materialize_records(tasks, predictions=predictions, adapter=adapter)
    if not records:
        raise DataError("no tasks to evaluate")

    results = [evaluate_record(record) for record in records]
    results.sort(key=lambda item: item["id"])
    ids = [item["id"] for item in results]
    if len(ids) != len(set(ids)):
        raise DataError("duplicate task ids in evaluation records")

    return {
        "harness": HARNESS_NAME,
        "version": HARNESS_VERSION,
        "checkpoint": checkpoint,
        "n_tasks": len(results),
        "metrics": _aggregate_metrics(results),
        "tasks": results,
    }


def run_evaluation_from_paths(
    *,
    tasks_path: str | Path | None = None,
    predictions_path: str | Path | None = None,
    input_path: str | Path | None = None,
    adapter: CheckpointAdapter | None = None,
    checkpoint: str = "checkpoint",
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load datasets from disk, run evaluation, and optionally write the report."""

    if input_path is not None:
        if tasks_path is not None or predictions_path is not None:
            raise ValidationError("use --input or --tasks/--predictions, not both")
        records = load_records(input_path)
        report = run_evaluation(records, checkpoint=checkpoint)
    else:
        if tasks_path is None:
            raise ValidationError("tasks path is required unless --input is provided")
        tasks = load_records(tasks_path)
        predictions = load_records(predictions_path) if predictions_path is not None else None
        if predictions is None and adapter is None:
            raise ValidationError("provide predictions or an adapter")
        report = run_evaluation(
            tasks,
            predictions=predictions,
            adapter=adapter,
            checkpoint=checkpoint,
        )

    if output_path is not None:
        write_json(output_path, report)
    return report
