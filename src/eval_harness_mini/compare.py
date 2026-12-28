"""Two-checkpoint regression comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eval_harness_mini.errors import DataError, ValidationError
from eval_harness_mini.io import write_json
from eval_harness_mini.runner import run_evaluation_from_paths


def _require_report(report: dict[str, Any], label: str) -> dict[str, Any]:
    if not isinstance(report, dict):
        raise ValidationError(f"{label} report must be an object")
    if "metrics" not in report or "tasks" not in report:
        raise ValidationError(f"{label} report must contain metrics and tasks")
    if not isinstance(report["metrics"], dict) or not isinstance(report["tasks"], list):
        raise ValidationError(f"{label} report has invalid metrics or tasks")
    return report


def _task_index(report: dict[str, Any], label: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for task in report["tasks"]:
        if not isinstance(task, dict) or "id" not in task or "score" not in task:
            raise ValidationError(f"{label} report contains an invalid task entry")
        task_id = task["id"]
        if task_id in indexed:
            raise DataError(f"{label} report has duplicate task id {task_id!r}")
        indexed[task_id] = task
    return indexed


def _status(delta: float, threshold: float, tie_tolerance: float) -> str:
    if abs(delta) <= tie_tolerance:
        return "tie"
    if delta > 0:
        return "improvement"
    if delta < -threshold:
        return "regression"
    return "decline"


def _relative_delta(baseline: float, candidate: float) -> float | None:
    if baseline == 0.0:
        if candidate == 0.0:
            return 0.0
        return None
    return (candidate - baseline) / baseline


def compare_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    threshold: float = 0.0,
    tie_tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Compare two evaluation reports and flag regressions past ``threshold``.

    ``threshold`` is an absolute score drop. A metric or task whose candidate
    score is lower than baseline by more than ``threshold`` is a regression.
    Smaller drops are reported as ``decline`` and do not fail the gate.
    """

    if threshold < 0:
        raise ValidationError("threshold must be >= 0")
    if tie_tolerance < 0:
        raise ValidationError("tie_tolerance must be >= 0")

    baseline = _require_report(baseline, "baseline")
    candidate = _require_report(candidate, "candidate")

    baseline_tasks = _task_index(baseline, "baseline")
    candidate_tasks = _task_index(candidate, "candidate")
    if set(baseline_tasks) != set(candidate_tasks):
        missing = sorted(set(baseline_tasks) - set(candidate_tasks))
        extra = sorted(set(candidate_tasks) - set(baseline_tasks))
        raise DataError(
            "baseline and candidate reports must cover the same task ids; "
            f"missing={missing} extra={extra}"
        )

    metric_names = sorted(set(baseline["metrics"]) | set(candidate["metrics"]))
    metrics: dict[str, Any] = {}
    regressions: list[str] = []
    for name in metric_names:
        if name not in baseline["metrics"] or name not in candidate["metrics"]:
            raise DataError(f"metric {name!r} is missing from one of the reports")
        base_value = float(baseline["metrics"][name])
        cand_value = float(candidate["metrics"][name])
        delta = cand_value - base_value
        status = _status(delta, threshold, tie_tolerance)
        metrics[name] = {
            "baseline": base_value,
            "candidate": cand_value,
            "absolute_delta": delta,
            "relative_delta": _relative_delta(base_value, cand_value),
            "status": status,
        }
        if status == "regression":
            regressions.append(f"metric:{name}")

    task_rows: list[dict[str, Any]] = []
    counts = {"improved": 0, "regressed": 0, "tied": 0, "declined": 0}
    for task_id in sorted(baseline_tasks):
        base_task = baseline_tasks[task_id]
        cand_task = candidate_tasks[task_id]
        if base_task.get("evaluator") != cand_task.get("evaluator"):
            raise DataError(f"task {task_id!r} evaluator mismatch between reports")
        base_score = float(base_task["score"])
        cand_score = float(cand_task["score"])
        delta = cand_score - base_score
        status = _status(delta, threshold, tie_tolerance)
        if status == "improvement":
            counts["improved"] += 1
        elif status == "regression":
            counts["regressed"] += 1
            regressions.append(f"task:{task_id}")
        elif status == "tie":
            counts["tied"] += 1
        else:
            counts["declined"] += 1
        task_rows.append(
            {
                "id": task_id,
                "evaluator": base_task.get("evaluator"),
                "baseline": base_score,
                "candidate": cand_score,
                "absolute_delta": delta,
                "relative_delta": _relative_delta(base_score, cand_score),
                "status": status,
            }
        )

    return {
        "baseline": baseline.get("checkpoint", "baseline"),
        "candidate": candidate.get("checkpoint", "candidate"),
        "threshold": float(threshold),
        "tie_tolerance": float(tie_tolerance),
        "metrics": metrics,
        "tasks": task_rows,
        "counts": counts,
        "regressions": regressions,
        "passed_gate": len(regressions) == 0,
    }


def compare_from_paths(
    *,
    baseline_report: str | Path | None = None,
    candidate_report: str | Path | None = None,
    tasks_path: str | Path | None = None,
    baseline_predictions: str | Path | None = None,
    candidate_predictions: str | Path | None = None,
    threshold: float = 0.0,
    tie_tolerance: float = 1e-12,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compare reports from disk, or run both checkpoints and then compare."""

    from eval_harness_mini.io import load_records

    if baseline_report is not None or candidate_report is not None:
        if baseline_report is None or candidate_report is None:
            raise ValidationError("both --baseline and --candidate reports are required")
        if any(
            value is not None for value in (tasks_path, baseline_predictions, candidate_predictions)
        ):
            raise ValidationError("provide reports or prediction files, not both")
        baseline_payload = _load_report(baseline_report)
        candidate_payload = _load_report(candidate_report)
    else:
        if tasks_path is None or baseline_predictions is None or candidate_predictions is None:
            raise ValidationError(
                "provide --baseline/--candidate reports or "
                "--tasks with --baseline-predictions and --candidate-predictions"
            )
        load_records(tasks_path)
        baseline_payload = run_evaluation_from_paths(
            tasks_path=tasks_path,
            predictions_path=baseline_predictions,
            checkpoint="baseline",
        )
        candidate_payload = run_evaluation_from_paths(
            tasks_path=tasks_path,
            predictions_path=candidate_predictions,
            checkpoint="candidate",
        )

    comparison = compare_reports(
        baseline_payload,
        candidate_payload,
        threshold=threshold,
        tie_tolerance=tie_tolerance,
    )
    if output_path is not None:
        write_json(output_path, comparison)
    return comparison


def _load_report(path: str | Path) -> dict[str, Any]:
    import json

    file_path = Path(path)
    if not file_path.is_file():
        raise DataError(f"file not found: {file_path}")
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DataError(f"{file_path}: invalid JSON ({exc.msg})") from exc
    if not isinstance(payload, dict):
        raise DataError(f"{file_path}: report must be a JSON object")
    return payload
