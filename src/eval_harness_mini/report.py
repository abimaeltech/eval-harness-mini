"""Terminal table rendering for evaluation and comparison reports."""

from __future__ import annotations

from typing import Any


def _format_cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def render_table(headers: list[str], rows: list[list[Any]]) -> str:
    """Render a left-aligned ASCII table with a header underline."""

    formatted_rows = [[_format_cell(cell) for cell in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in formatted_rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def fmt(row: list[str]) -> str:
        return "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row))

    lines = [fmt(headers), "  ".join("-" * width for width in widths)]
    lines.extend(fmt(row) for row in formatted_rows)
    return "\n".join(lines)


def render_evaluation_table(report: dict[str, Any]) -> str:
    """Render per-task scores and the aggregate metric summary."""

    task_rows = [
        [
            task["id"],
            task["evaluator"],
            task["score"],
            "pass" if task["passed"] else "fail",
        ]
        for task in report["tasks"]
    ]
    metric_rows = [[name, value] for name, value in report["metrics"].items()]
    parts = [
        f"checkpoint: {report['checkpoint']}",
        f"tasks: {report['n_tasks']}",
        "",
        "Per-task results",
        render_table(["id", "evaluator", "score", "status"], task_rows),
        "",
        "Aggregate metrics",
        render_table(["metric", "value"], metric_rows),
    ]
    return "\n".join(parts)


def render_comparison_table(report: dict[str, Any]) -> str:
    """Render metric deltas and per-task comparison outcomes."""

    metric_rows = []
    for name, payload in report["metrics"].items():
        relative = payload["relative_delta"]
        relative_text = "-" if relative is None else f"{relative * 100:.2f}%"
        metric_rows.append(
            [
                name,
                payload["baseline"],
                payload["candidate"],
                payload["absolute_delta"],
                relative_text,
                payload["status"],
            ]
        )

    task_rows = [
        [
            task["id"],
            task["evaluator"],
            task["baseline"],
            task["candidate"],
            task["absolute_delta"],
            task["status"],
        ]
        for task in report["tasks"]
    ]

    gate = "pass" if report["passed_gate"] else "fail"
    parts = [
        f"baseline: {report['baseline']}",
        f"candidate: {report['candidate']}",
        f"threshold: {report['threshold']:.4f}",
        f"gate: {gate}",
        "",
        "Metric deltas",
        render_table(
            ["metric", "baseline", "candidate", "abs_delta", "rel_delta", "status"],
            metric_rows,
        ),
        "",
        "Per-task comparison",
        render_table(
            ["id", "evaluator", "baseline", "candidate", "abs_delta", "status"],
            task_rows,
        ),
        "",
        (
            "counts: "
            f"improved={report['counts']['improved']}  "
            f"regressed={report['counts']['regressed']}  "
            f"tied={report['counts']['tied']}"
        ),
    ]
    if report["regressions"]:
        parts.append("regressions: " + ", ".join(report["regressions"]))
    return "\n".join(parts)
