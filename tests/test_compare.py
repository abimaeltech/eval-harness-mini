"""Behavioral tests for two-checkpoint regression comparison."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval_harness_mini.compare import compare_from_paths, compare_reports
from eval_harness_mini.report import render_comparison_table
from eval_harness_mini.runner import run_evaluation_from_paths

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "examples" / "tasks.jsonl"
BASELINE = ROOT / "examples" / "baseline.jsonl"
CANDIDATE = ROOT / "examples" / "candidate.jsonl"


def _reports() -> tuple[dict, dict]:
    baseline = run_evaluation_from_paths(
        tasks_path=TASKS,
        predictions_path=BASELINE,
        checkpoint="baseline",
    )
    candidate = run_evaluation_from_paths(
        tasks_path=TASKS,
        predictions_path=CANDIDATE,
        checkpoint="candidate",
    )
    return baseline, candidate


def test_compare_detects_regressions_and_improvements() -> None:
    baseline, candidate = _reports()
    comparison = compare_reports(baseline, candidate, threshold=0.0)
    by_id = {task["id"]: task for task in comparison["tasks"]}

    assert by_id["arith-product"]["status"] == "tie"
    assert by_id["geo-france"]["status"] == "tie"
    assert by_id["chem-gold"]["status"] == "regression"
    assert by_id["code-add"]["status"] == "improvement"
    assert by_id["code-is-even"]["status"] == "regression"
    assert by_id["validate-email"]["status"] == "regression"
    assert comparison["counts"]["regressed"] >= 1
    assert comparison["counts"]["improved"] >= 1
    assert comparison["passed_gate"] is False
    assert "metric:overall" in comparison["regressions"]
    overall = comparison["metrics"]["overall"]
    assert overall["absolute_delta"] == pytest.approx(overall["candidate"] - overall["baseline"])
    assert overall["relative_delta"] == pytest.approx(
        overall["absolute_delta"] / overall["baseline"]
    )


def test_threshold_allows_small_declines() -> None:
    baseline, candidate = _reports()
    strict = compare_reports(baseline, candidate, threshold=0.0)
    loose = compare_reports(baseline, candidate, threshold=1.0)
    assert strict["passed_gate"] is False
    assert loose["passed_gate"] is True
    declined = [task for task in loose["tasks"] if task["status"] == "decline"]
    assert declined


def test_identical_reports_pass_gate() -> None:
    baseline, _ = _reports()
    comparison = compare_reports(baseline, baseline, threshold=0.0)
    assert comparison["passed_gate"] is True
    assert comparison["counts"]["tied"] == baseline["n_tasks"]
    assert comparison["metrics"]["overall"]["absolute_delta"] == 0.0


def test_comparison_table_and_json_are_renderable() -> None:
    baseline, candidate = _reports()
    comparison = compare_reports(baseline, candidate)
    table = render_comparison_table(comparison)
    assert "Metric deltas" in table
    assert "Per-task comparison" in table
    assert "chem-gold" in table
    assert "regression" in table
    payload = json.loads(json.dumps(comparison, sort_keys=True))
    assert payload["baseline"] == "baseline"
    assert payload["candidate"] == "candidate"
    assert "metrics" in payload


def test_compare_from_prediction_paths(tmp_path: Path) -> None:
    output = tmp_path / "compare.json"
    comparison = compare_from_paths(
        tasks_path=TASKS,
        baseline_predictions=BASELINE,
        candidate_predictions=CANDIDATE,
        output_path=output,
    )
    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["passed_gate"] is False
    assert comparison["counts"]["regressed"] == loaded["counts"]["regressed"]


def test_compare_from_saved_reports(tmp_path: Path) -> None:
    baseline, candidate = _reports()
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
    comparison = compare_from_paths(
        baseline_report=baseline_path,
        candidate_report=candidate_path,
    )
    assert comparison["passed_gate"] is False
