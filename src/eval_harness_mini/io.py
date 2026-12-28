"""JSON / JSONL loading and deterministic record joining."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval_harness_mini.errors import DataError


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSON array, a JSON object with a records key, or a JSONL file."""

    file_path = Path(path)
    if not file_path.is_file():
        raise DataError(f"file not found: {file_path}")

    suffix = file_path.suffix.lower()
    text = file_path.read_text(encoding="utf-8")
    if suffix == ".jsonl":
        return _load_jsonl(text, file_path)
    if suffix == ".json":
        return _load_json(text, file_path)
    # Fall back to JSON first, then JSONL, so extension-less files still work.
    try:
        return _load_json(text, file_path)
    except DataError:
        return _load_jsonl(text, file_path)


def _load_jsonl(text: str, file_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DataError(f"{file_path}:{line_number}: invalid JSON ({exc.msg})") from exc
        if not isinstance(item, dict):
            raise DataError(f"{file_path}:{line_number}: each JSONL record must be an object")
        records.append(item)
    if not records:
        raise DataError(f"{file_path}: no records found")
    return records


def _load_json(text: str, file_path: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DataError(f"{file_path}: invalid JSON ({exc.msg})") from exc

    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        for key in ("records", "tasks", "predictions", "items"):
            if key in payload:
                records = payload[key]
                break
        else:
            raise DataError(
                f"{file_path}: JSON object must contain records, tasks, predictions, or items"
            )
    else:
        raise DataError(f"{file_path}: JSON root must be an array or object")

    if not isinstance(records, list) or not records:
        raise DataError(f"{file_path}: record list must be a non-empty array")
    for index, item in enumerate(records):
        if not isinstance(item, dict):
            raise DataError(f"{file_path}: record {index} must be an object")
    return records


def index_by_id(records: list[dict[str, Any]], *, source: str) -> dict[str, dict[str, Any]]:
    """Index records by ``id``, rejecting missing or duplicate identifiers."""

    indexed: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        task_id = record.get("id")
        if not isinstance(task_id, str) or not task_id:
            raise DataError(f"{source}: record {index} is missing a non-empty string id")
        if task_id in indexed:
            raise DataError(f"{source}: duplicate id {task_id!r}")
        indexed[task_id] = record
    return indexed


def join_tasks_and_predictions(
    tasks: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join task specs with predictions by id. Every task must have a prediction."""

    task_index = index_by_id(tasks, source="tasks")
    pred_index = index_by_id(predictions, source="predictions")
    missing = sorted(set(task_index) - set(pred_index))
    extra = sorted(set(pred_index) - set(task_index))
    if missing:
        raise DataError(f"predictions missing ids: {missing}")
    if extra:
        raise DataError(f"predictions contain unknown ids: {extra}")

    joined: list[dict[str, Any]] = []
    for task_id in sorted(task_index):
        merged = dict(task_index[task_id])
        prediction = pred_index[task_id]
        for key, value in prediction.items():
            if key == "id":
                continue
            merged[key] = value
        joined.append(merged)
    return joined


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write pretty, deterministic JSON with a trailing newline."""

    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
