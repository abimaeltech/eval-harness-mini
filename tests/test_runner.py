"""Behavioral tests for the deterministic evaluation runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval_harness_mini.errors import DataError
from eval_harness_mini.runner import CallableAdapter, run_evaluation, run_evaluation_from_paths

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "examples" / "tasks.jsonl"
BASELINE = ROOT / "examples" / "baseline.jsonl"
COMBINED = ROOT / "examples" / "combined.json"


def test_runner_scores_example_baseline() -> None:
    report = run_evaluation_from_paths(
        tasks_path=TASKS,
        predictions_path=BASELINE,
        checkpoint="baseline",
    )
    assert report["checkpoint"] == "baseline"
    assert report["n_tasks"] == 9
    assert [task["id"] for task in report["tasks"]] == sorted(
        task["id"] for task in report["tasks"]
    )
    by_id = {task["id"]: task for task in report["tasks"]}
    assert by_id["arith-product"]["score"] == 1.0
    assert by_id["chem-gold"]["score"] == 1.0
    assert by_id["geo-france"]["score"] == 1.0
    assert by_id["validate-email"]["passed"] is True
    assert by_id["struct-forecast"]["passed"] is True
    assert by_id["code-add"]["details"]["n"] == 5
    assert by_id["code-add"]["details"]["c"] == 3
    assert by_id["code-add"]["score"] == pytest.approx(0.6)
    assert "overall" in report["metrics"]
    assert report["metrics"]["exact_match"] == pytest.approx(1.0)


def test_runner_is_deterministic() -> None:
    first = run_evaluation_from_paths(
        tasks_path=TASKS,
        predictions_path=BASELINE,
        checkpoint="baseline",
    )
    second = run_evaluation_from_paths(
        tasks_path=TASKS,
        predictions_path=BASELINE,
        checkpoint="baseline",
    )
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_runner_accepts_combined_json() -> None:
    report = run_evaluation_from_paths(input_path=COMBINED, checkpoint="combined")
    assert report["n_tasks"] == 2
    assert report["metrics"]["overall"] == pytest.approx(1.0)


def test_callable_checkpoint_adapter() -> None:
    tasks = [
        {
            "id": "chem-gold",
            "evaluator": "exact_match",
            "reference": "Au",
            "normalize": {"lowercase": True, "strip": True},
        }
    ]

    def predict(task: dict) -> str:
        assert task["id"] == "chem-gold"
        return "au"

    report = run_evaluation(
        tasks,
        adapter=CallableAdapter("lookup", predict),
        checkpoint="lookup",
    )
    assert report["tasks"][0]["passed"] is True
    assert report["metrics"]["overall"] == 1.0


def test_missing_prediction_id_raises(tmp_path: Path) -> None:
    predictions = tmp_path / "preds.jsonl"
    predictions.write_text('{"id": "arith-product", "prediction": "51"}\n', encoding="utf-8")
    with pytest.raises(DataError):
        run_evaluation_from_paths(tasks_path=TASKS, predictions_path=predictions)


def test_jsonl_loader_rejects_invalid_line(tmp_path: Path) -> None:
    broken = tmp_path / "broken.jsonl"
    broken.write_text('{"id": "a"}\n{not json}\n', encoding="utf-8")
    with pytest.raises(DataError):
        run_evaluation_from_paths(input_path=broken)


def test_write_report(tmp_path: Path) -> None:
    output = tmp_path / "report.json"
    report = run_evaluation_from_paths(
        tasks_path=TASKS,
        predictions_path=BASELINE,
        checkpoint="baseline",
        output_path=output,
    )
    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["n_tasks"] == report["n_tasks"]
    assert loaded["metrics"] == report["metrics"]
