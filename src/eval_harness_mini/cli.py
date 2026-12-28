"""Command-line interface for eval-harness-mini."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from eval_harness_mini.compare import compare_from_paths
from eval_harness_mini.errors import EvalHarnessError
from eval_harness_mini.pass_at_k import pass_at_k
from eval_harness_mini.report import render_comparison_table, render_evaluation_table
from eval_harness_mini.runner import load_adapter, run_evaluation_from_paths

EXIT_OK = 0
EXIT_GATE = 1
EXIT_ERROR = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval-harness-mini",
        description=(
            "Deterministic checkpoint evaluation harness with pass@k, "
            "structured checks, and regression diffs."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Evaluate a prediction dataset or checkpoint adapter")
    run.add_argument("--input", help="Combined JSON/JSONL file with tasks and predictions")
    run.add_argument("--tasks", help="Task JSON/JSONL file")
    run.add_argument("--predictions", help="Prediction JSON/JSONL file")
    run.add_argument(
        "--adapter",
        help="Checkpoint adapter as module:function (receives a task dict)",
    )
    run.add_argument("--checkpoint", default="checkpoint", help="Checkpoint name for the report")
    run.add_argument("--output", help="Write the JSON report to this path")
    run.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="Stdout format (default: table)",
    )

    compare = sub.add_parser("compare", help="Compare baseline and candidate checkpoints")
    compare.add_argument("--baseline", help="Baseline evaluation report JSON")
    compare.add_argument("--candidate", help="Candidate evaluation report JSON")
    compare.add_argument("--tasks", help="Task JSON/JSONL file when comparing predictions")
    compare.add_argument("--baseline-predictions", help="Baseline prediction JSON/JSONL")
    compare.add_argument("--candidate-predictions", help="Candidate prediction JSON/JSONL")
    compare.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Absolute score drop that counts as a regression (default: 0.0)",
    )
    compare.add_argument(
        "--tie-tolerance",
        type=float,
        default=1e-12,
        help="Absolute delta treated as a tie (default: 1e-12)",
    )
    compare.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with status 1 when the regression gate fails",
    )
    compare.add_argument("--output", help="Write the JSON comparison report to this path")
    compare.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="Stdout format (default: table)",
    )

    pak = sub.add_parser("pass-at-k", help="Compute the unbiased pass@k estimator")
    pak.add_argument("--n", type=int, required=True, help="Total samples")
    pak.add_argument("--c", type=int, required=True, help="Correct samples")
    pak.add_argument("--k", type=int, required=True, help="k for pass@k")
    pak.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="Stdout format (default: table)",
    )
    return parser


def _print_payload(payload: dict[str, Any], fmt: str, table: str) -> None:
    if fmt == "json":
        sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(table + "\n")


def _run_command(args: argparse.Namespace) -> int:
    adapter = load_adapter(args.adapter, name=args.checkpoint) if args.adapter else None
    report = run_evaluation_from_paths(
        tasks_path=args.tasks,
        predictions_path=args.predictions,
        input_path=args.input,
        adapter=adapter,
        checkpoint=args.checkpoint,
        output_path=args.output,
    )
    _print_payload(report, args.format, render_evaluation_table(report))
    return EXIT_OK


def _compare_command(args: argparse.Namespace) -> int:
    comparison = compare_from_paths(
        baseline_report=args.baseline,
        candidate_report=args.candidate,
        tasks_path=args.tasks,
        baseline_predictions=args.baseline_predictions,
        candidate_predictions=args.candidate_predictions,
        threshold=args.threshold,
        tie_tolerance=args.tie_tolerance,
        output_path=args.output,
    )
    _print_payload(comparison, args.format, render_comparison_table(comparison))
    if args.fail_on_regression and not comparison["passed_gate"]:
        return EXIT_GATE
    return EXIT_OK


def _pass_at_k_command(args: argparse.Namespace) -> int:
    score = pass_at_k(args.n, args.c, args.k)
    payload = {"n": args.n, "c": args.c, "k": args.k, "pass_at_k": score}
    table = f"n={args.n}  c={args.c}  k={args.k}  pass@k={score:.6f}"
    _print_payload(payload, args.format, table)
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        if args.command == "run":
            return _run_command(args)
        if args.command == "compare":
            return _compare_command(args)
        if args.command == "pass-at-k":
            return _pass_at_k_command(args)
        parser.error(f"unknown command {args.command}")
        return EXIT_ERROR
    except EvalHarnessError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return EXIT_ERROR
    except BrokenPipeError:
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
