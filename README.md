# eval-harness-mini

Fast, deterministic CPU evaluation harness for checkpoint predictions. Score
JSON/JSONL datasets with unbiased **pass@k**, configurable **exact-match**,
**regex** extraction, and **structured JSON** validation, then compare two
checkpoints and fail CI when metrics regress.

## Why this exists

Training loops need a small, reproducible scorer that does not depend on GPUs,
network calls, or opaque benchmark wrappers. `eval-harness-mini` evaluates real
prediction files (or a Python checkpoint adapter), writes machine-readable
reports, and diffs a candidate checkpoint against a baseline.

## Architecture

```mermaid
flowchart LR
    tasks[Tasks JSON/JSONL] --> runner[Deterministic runner]
    preds[Predictions JSON/JSONL] --> runner
    adapter[Checkpoint adapter] --> runner
    runner --> evaluators[Evaluators]
    evaluators --> pak[pass@k]
    evaluators --> em[exact-match]
    evaluators --> rx[regex]
    evaluators --> js[JSON schema]
    runner --> report[JSON + table report]
    report --> compare[Two-checkpoint compare]
    compare --> gate[CI regression gate]
```

See [docs/architecture.md](docs/architecture.md) for module responsibilities.

## Features

- Unbiased pass@k: `1 - comb(n - c, k) / comb(n, k)`, including `n - c < k`,
  `k > n`, and invalid `n`/`c`/`k`.
- Exact-match with strip, lowercase, whitespace collapse, and punctuation removal.
- Regex `search` / `fullmatch`, named or numbered capture groups, and `re` flags.
- JSON parsing plus nested schema checks: required keys, types, enums, numeric
  bounds, arrays, and `additionalProperties`.
- Deterministic runner for JSON/JSONL datasets or `module:function` adapters.
- Aggregate metrics and per-task results as JSON and terminal tables.
- Two-checkpoint comparison with absolute/relative deltas, improvement /
  regression / tie labels, configurable thresholds, and optional non-zero exit.

## Installation

Requires Python 3.11+ and NumPy.

```bash
python3 -m pip install -e ".[dev]"
```

## CLI

Evaluate a baseline checkpoint:

```bash
eval-harness-mini run \
  --tasks examples/tasks.jsonl \
  --predictions examples/baseline.jsonl \
  --checkpoint baseline \
  --output /tmp/baseline.json \
  --format table
```

Evaluate a candidate and compare reports:

```bash
eval-harness-mini run \
  --tasks examples/tasks.jsonl \
  --predictions examples/candidate.jsonl \
  --checkpoint candidate \
  --output /tmp/candidate.json

eval-harness-mini compare \
  --baseline /tmp/baseline.json \
  --candidate /tmp/candidate.json \
  --format table

eval-harness-mini compare \
  --baseline /tmp/baseline.json \
  --candidate /tmp/candidate.json \
  --format json \
  --fail-on-regression
```

Compare prediction files directly:

```bash
eval-harness-mini compare \
  --tasks examples/tasks.jsonl \
  --baseline-predictions examples/baseline.jsonl \
  --candidate-predictions examples/candidate.jsonl
```

Compute pass@k:

```bash
eval-harness-mini pass-at-k --n 10 --c 3 --k 1 --format json
```

Score a Python adapter (`predict(task) -> prediction`):

```bash
PYTHONPATH=. eval-harness-mini run \
  --tasks examples/tasks.jsonl \
  --adapter examples.checkpoint_adapter:predict \
  --checkpoint adapter
```

Exit codes: `0` success, `1` regression gate failure (`--fail-on-regression`),
`2` input or validation error.

## Python API

```python
from eval_harness_mini import compare_reports, pass_at_k, run_evaluation

score = pass_at_k(n=10, c=3, k=1)  # 0.3

report = run_evaluation(
    tasks=[
        {
            "id": "chem-gold",
            "evaluator": "exact_match",
            "reference": "Au",
            "normalize": {"lowercase": True, "strip": True},
        }
    ],
    predictions=[{"id": "chem-gold", "prediction": "au"}],
    checkpoint="baseline",
)

comparison = compare_reports(baseline_report, candidate_report, threshold=0.0)
assert "passed_gate" in comparison
```

## Dataset format

Tasks (`examples/tasks.jsonl`) declare the evaluator and ground truth.
Predictions (`examples/baseline.jsonl`) supply `prediction`, `samples`, or
precomputed `n`/`c` keyed by the same `id`.

Supported `evaluator` values: `exact_match`, `pass_at_k`, `regex`, `json_schema`.

## Captured CPU run

The following output was produced in this environment on Python 3.12 / NumPy
1.26.4 by running the example datasets through the installed CLI.

Baseline evaluation (`eval-harness-mini run ... --checkpoint baseline`):

```
checkpoint: baseline
tasks: 9

Per-task results
id                evaluator    score   status
----------------  -----------  ------  ------
arith-product     exact_match  1.0000  pass
chem-gold         exact_match  1.0000  pass
code-add          pass_at_k    0.6000  pass
code-is-even      pass_at_k    0.9000  pass
extract-iso-date  regex        1.0000  pass
geo-france        exact_match  1.0000  pass
struct-forecast   json_schema  1.0000  pass
struct-route      json_schema  1.0000  pass
validate-email    regex        1.0000  pass

Aggregate metrics
metric       value
-----------  ------
exact_match  1.0000
json_schema  1.0000
overall      0.9444
pass_at_k    0.7500
pass_rate    1.0000
regex        1.0000
```

`code-add` uses five exact-match samples with three correct answers, so
pass@1 = `1 - comb(2, 1) / comb(5, 1) = 0.6`. `code-is-even` uses `n=5`,
`c=3`, `k=2`, so pass@2 = `1 - comb(2, 2) / comb(5, 2) = 0.9`.

Candidate vs baseline comparison:

```
baseline: baseline
candidate: candidate
threshold: 0.0000
gate: fail

Metric deltas
metric       baseline  candidate  abs_delta  rel_delta  status
-----------  --------  ---------  ---------  ---------  ----------
exact_match  1.0000    0.6667     -0.3333    -33.33%    regression
json_schema  1.0000    1.0000     0.0000     0.00%      tie
overall      0.9444    0.7222     -0.2222    -23.53%    regression
pass_at_k    0.7500    0.7500     0.0000     0.00%      tie
pass_rate    1.0000    0.7778     -0.2222    -22.22%    regression
regex        1.0000    0.5000     -0.5000    -50.00%    regression

Per-task comparison
id                evaluator    baseline  candidate  abs_delta  status
----------------  -----------  --------  ---------  ---------  -----------
arith-product     exact_match  1.0000    1.0000     0.0000     tie
chem-gold         exact_match  1.0000    0.0000     -1.0000    regression
code-add          pass_at_k    0.6000    0.8000     0.2000     improvement
code-is-even      pass_at_k    0.9000    0.7000     -0.2000    regression
extract-iso-date  regex        1.0000    1.0000     0.0000     tie
geo-france        exact_match  1.0000    1.0000     0.0000     tie
struct-forecast   json_schema  1.0000    1.0000     0.0000     tie
struct-route      json_schema  1.0000    1.0000     0.0000     tie
validate-email    regex        1.0000    0.0000     -1.0000    regression

counts: improved=1  regressed=3  tied=5
```

Verification commands from the same environment:

```
python3 -m pytest -q
# 80 passed in 0.14s

ruff check .
# All checks passed!

ruff format --check .
# 24 files already formatted
```

`eval-harness-mini compare ... --fail-on-regression` exited `1` on this pair,
which is the intended CI gate behavior.

## Project structure

```
eval-harness-mini/
├── docs/architecture.md
├── examples/
│   ├── tasks.jsonl
│   ├── baseline.jsonl
│   ├── candidate.jsonl
│   ├── combined.json
│   └── checkpoint_adapter.py
├── src/eval_harness_mini/
│   ├── cli.py
│   ├── compare.py
│   ├── evaluate.py
│   ├── exact_match.py
│   ├── json_schema.py
│   ├── pass_at_k.py
│   ├── regex_eval.py
│   ├── report.py
│   └── runner.py
├── tests/
├── pyproject.toml
├── LICENSE
└── README.md
```

## License

MIT. See [LICENSE](LICENSE).
