"""CLI commands, output formats, and exit codes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval_harness_mini.cli import EXIT_ERROR, EXIT_GATE, EXIT_OK, main

ROOT = Path(__file__).resolve().parents[1]
TASKS = str(ROOT / "examples" / "tasks.jsonl")
BASELINE = str(ROOT / "examples" / "baseline.jsonl")
CANDIDATE = str(ROOT / "examples" / "candidate.jsonl")


def test_cli_run_table_and_json(capsys) -> None:
    code = main(
        [
            "run",
            "--tasks",
            TASKS,
            "--predictions",
            BASELINE,
            "--checkpoint",
            "baseline",
            "--format",
            "table",
        ]
    )
    captured = capsys.readouterr()
    assert code == EXIT_OK
    assert "checkpoint: baseline" in captured.out
    assert "arith-product" in captured.out
    assert "Aggregate metrics" in captured.out

    code = main(
        [
            "run",
            "--tasks",
            TASKS,
            "--predictions",
            BASELINE,
            "--checkpoint",
            "baseline",
            "--format",
            "json",
        ]
    )
    captured = capsys.readouterr()
    assert code == EXIT_OK
    payload = json.loads(captured.out)
    assert payload["n_tasks"] == 9
    assert payload["checkpoint"] == "baseline"


def test_cli_run_writes_output(tmp_path: Path, capsys) -> None:
    output = tmp_path / "baseline.json"
    code = main(
        [
            "run",
            "--tasks",
            TASKS,
            "--predictions",
            BASELINE,
            "--checkpoint",
            "baseline",
            "--output",
            str(output),
            "--format",
            "json",
        ]
    )
    capsys.readouterr()
    assert code == EXIT_OK
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["metrics"]["exact_match"] == 1.0


def test_cli_compare_table_json_and_gate(tmp_path: Path, capsys) -> None:
    baseline_report = tmp_path / "baseline.json"
    candidate_report = tmp_path / "candidate.json"
    assert (
        main(
            [
                "run",
                "--tasks",
                TASKS,
                "--predictions",
                BASELINE,
                "--checkpoint",
                "baseline",
                "--output",
                str(baseline_report),
                "--format",
                "json",
            ]
        )
        == EXIT_OK
    )
    assert (
        main(
            [
                "run",
                "--tasks",
                TASKS,
                "--predictions",
                CANDIDATE,
                "--checkpoint",
                "candidate",
                "--output",
                str(candidate_report),
                "--format",
                "json",
            ]
        )
        == EXIT_OK
    )
    capsys.readouterr()

    code = main(
        [
            "compare",
            "--baseline",
            str(baseline_report),
            "--candidate",
            str(candidate_report),
            "--format",
            "table",
        ]
    )
    captured = capsys.readouterr()
    assert code == EXIT_OK
    assert "Metric deltas" in captured.out
    assert "gate: fail" in captured.out

    code = main(
        [
            "compare",
            "--baseline",
            str(baseline_report),
            "--candidate",
            str(candidate_report),
            "--format",
            "json",
            "--fail-on-regression",
        ]
    )
    captured = capsys.readouterr()
    assert code == EXIT_GATE
    payload = json.loads(captured.out)
    assert payload["passed_gate"] is False
    assert payload["counts"]["regressed"] >= 1


def test_cli_compare_prediction_files(capsys) -> None:
    code = main(
        [
            "compare",
            "--tasks",
            TASKS,
            "--baseline-predictions",
            BASELINE,
            "--candidate-predictions",
            CANDIDATE,
            "--format",
            "json",
        ]
    )
    captured = capsys.readouterr()
    assert code == EXIT_OK
    payload = json.loads(captured.out)
    assert payload["passed_gate"] is False


def test_cli_pass_at_k(capsys) -> None:
    code = main(["pass-at-k", "--n", "10", "--c", "3", "--k", "1", "--format", "json"])
    captured = capsys.readouterr()
    assert code == EXIT_OK
    payload = json.loads(captured.out)
    assert payload["pass_at_k"] == pytest.approx(0.3)


def test_cli_invalid_pass_at_k_exit_code(capsys) -> None:
    code = main(["pass-at-k", "--n", "5", "--c", "1", "--k", "9"])
    captured = capsys.readouterr()
    assert code == EXIT_ERROR
    assert "k cannot exceed n" in captured.err


def test_cli_missing_file_exit_code(capsys) -> None:
    code = main(["run", "--tasks", "missing-tasks.jsonl", "--predictions", BASELINE])
    captured = capsys.readouterr()
    assert code == EXIT_ERROR
    assert "file not found" in captured.err


def test_cli_adapter(capsys, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT))
    code = main(
        [
            "run",
            "--tasks",
            TASKS,
            "--adapter",
            "examples.checkpoint_adapter:predict",
            "--checkpoint",
            "adapter",
            "--format",
            "json",
        ]
    )
    captured = capsys.readouterr()
    assert code == EXIT_OK
    payload = json.loads(captured.out)
    assert payload["checkpoint"] == "adapter"
    assert payload["n_tasks"] == 9
