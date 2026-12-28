# Architecture

`eval-harness-mini` is a CPU-only evaluation harness. It scores checkpoint
predictions with deterministic evaluators, writes JSON reports, and compares
two checkpoints for regressions.

## Data flow

```mermaid
flowchart TD
    tasks[Task JSON / JSONL]
    preds[Prediction JSON / JSONL]
    adapter[Checkpoint adapter]
    join[Deterministic join by task id]
    dispatch[Evaluator dispatch]
    em[exact-match]
    pak[pass@k]
    rx[regex]
    js[JSON schema]
    report[Per-task + aggregate report]
    compare[Two-checkpoint comparison]
    gate[CI regression gate]

    tasks --> join
    preds --> join
    adapter --> join
    join --> dispatch
    dispatch --> em
    dispatch --> pak
    dispatch --> rx
    dispatch --> js
    em --> report
    pak --> report
    rx --> report
    js --> report
    report --> compare
    compare --> gate
```

## Modules

| Module | Role |
| --- | --- |
| `pass_at_k.py` | Unbiased estimator `1 - comb(n-c, k) / comb(n, k)` |
| `exact_match.py` | String equality after configurable normalization |
| `regex_eval.py` | `search` / `fullmatch`, flags, capture groups |
| `json_schema.py` | JSON parsing and nested schema validation |
| `evaluate.py` | Per-record dispatch |
| `runner.py` | Dataset loading, adapters, aggregation |
| `compare.py` | Absolute/relative deltas and regression gating |
| `report.py` | Terminal tables |
| `cli.py` | `run`, `compare`, and `pass-at-k` commands |

## Determinism

- Tasks are joined and emitted in sorted `id` order.
- Aggregation uses NumPy means over the scored task list.
- JSON reports are written with sorted keys.
- No random sampling is performed; pass@k uses the closed-form estimator.

## Report contract

An evaluation report contains `checkpoint`, `n_tasks`, `metrics`, and `tasks`.
Each task stores `id`, `evaluator`, `score`, `passed`, and evaluator `details`.

A comparison report contains metric deltas, per-task
`improvement` / `regression` / `tie` / `decline` labels, regression ids, and
`passed_gate`.
