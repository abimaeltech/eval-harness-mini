"""Exact-match evaluator with configurable text normalization."""

from __future__ import annotations

from typing import Any

from eval_harness_mini.errors import ValidationError
from eval_harness_mini.normalize import NormalizeConfig, normalize_text


def exact_match(
    prediction: Any,
    reference: Any,
    normalize: NormalizeConfig | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score a prediction against a reference after optional normalization.

    Returns a result dict with ``score`` in ``{0.0, 1.0}``, ``passed``, and
    the normalized strings that were compared.
    """

    if reference is None:
        raise ValidationError("exact_match requires a reference value")
    if prediction is None:
        raise ValidationError("exact_match requires a prediction value")

    config = NormalizeConfig.from_mapping(normalize)
    pred_norm = normalize_text(prediction, config)
    ref_norm = normalize_text(reference, config)
    matched = pred_norm == ref_norm
    return {
        "evaluator": "exact_match",
        "score": 1.0 if matched else 0.0,
        "passed": matched,
        "prediction": prediction if isinstance(prediction, str) else str(prediction),
        "reference": reference if isinstance(reference, str) else str(reference),
        "normalized_prediction": pred_norm,
        "normalized_reference": ref_norm,
        "normalize": config.to_dict(),
    }
