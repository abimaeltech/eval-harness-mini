"""Deterministic lookup adapter used by the CLI ``--adapter`` example."""

from __future__ import annotations

from typing import Any

_PREDICTIONS: dict[str, Any] = {
    "arith-product": "51",
    "chem-gold": "Au",
    "geo-france": "Paris",
    "code-add": {
        "samples": [
            "def add(a, b):\n    return a + b",
            "def add(a, b):\n    return a - b",
            "def add(a, b):\n    return a + b",
        ]
    },
    "code-is-even": {"n": 4, "c": 2},
    "extract-iso-date": "Logged on 2026-03-14",
    "validate-email": "ops@eval-harness.mini",
    "struct-forecast": {"prediction": '{"city": "Porto", "unit": "celsius", "high_c": 19}'},
    "struct-route": {
        "prediction": (
            '{"origin": "Braga", "destination": "Lisbon", "stops": [{"name": "Porto", "km": 55}]}'
        )
    },
}


def predict(task: dict[str, Any]) -> Any:
    """Return the stored prediction payload for ``task['id']``."""

    task_id = task["id"]
    if task_id not in _PREDICTIONS:
        raise KeyError(f"no adapter prediction for task {task_id!r}")
    return _PREDICTIONS[task_id]
