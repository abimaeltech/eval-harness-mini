"""Regex evaluator supporting search, fullmatch, flags, and capture groups."""

from __future__ import annotations

import re
from typing import Any

from eval_harness_mini.errors import ValidationError
from eval_harness_mini.exact_match import exact_match
from eval_harness_mini.normalize import NormalizeConfig

_FLAG_MAP: dict[str, re.RegexFlag] = {
    "IGNORECASE": re.IGNORECASE,
    "I": re.IGNORECASE,
    "MULTILINE": re.MULTILINE,
    "M": re.MULTILINE,
    "DOTALL": re.DOTALL,
    "S": re.DOTALL,
    "VERBOSE": re.VERBOSE,
    "X": re.VERBOSE,
    "ASCII": re.ASCII,
    "A": re.ASCII,
}


def parse_regex_flags(flags: Any) -> re.RegexFlag:
    """Parse a flag integer, name, or list of names into ``re`` flags."""

    if flags is None:
        return re.RegexFlag(0)
    if isinstance(flags, bool):
        raise ValidationError("regex flags must not be a boolean")
    if isinstance(flags, int):
        return re.RegexFlag(flags)
    if isinstance(flags, str):
        flags = [flags]
    if not isinstance(flags, (list, tuple)):
        raise ValidationError("regex flags must be an int, string, or list of strings")
    combined = re.RegexFlag(0)
    for item in flags:
        if not isinstance(item, str):
            raise ValidationError("regex flag names must be strings")
        key = item.strip().upper()
        if key not in _FLAG_MAP:
            raise ValidationError(f"unknown regex flag: {item}")
        combined |= _FLAG_MAP[key]
    return combined


def evaluate_regex(
    prediction: Any,
    pattern: str,
    *,
    mode: str = "search",
    flags: Any = None,
    group: int | str | None = None,
    expected: Any | None = None,
    normalize: NormalizeConfig | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate ``prediction`` against ``pattern``.

    ``mode`` is ``search`` or ``fullmatch``. When ``group`` is set, the named
    or numbered capture group is extracted. When ``expected`` is set, the
    extracted text (or the full prediction if no group is requested) is
    compared with exact-match using ``normalize``.
    """

    if prediction is None:
        raise ValidationError("regex evaluator requires a prediction")
    if not isinstance(pattern, str) or pattern == "":
        raise ValidationError("regex pattern must be a non-empty string")
    if mode not in {"search", "fullmatch"}:
        raise ValidationError("regex mode must be 'search' or 'fullmatch'")

    text = prediction if isinstance(prediction, str) else str(prediction)
    compiled_flags = parse_regex_flags(flags)
    try:
        compiled = re.compile(pattern, compiled_flags)
    except re.error as exc:
        raise ValidationError(f"invalid regex pattern: {exc}") from exc

    matcher = compiled.fullmatch if mode == "fullmatch" else compiled.search
    match = matcher(text)
    extracted: str | None = None
    matched = match is not None

    if matched and group is not None:
        try:
            extracted = match.group(group)
        except IndexError as exc:
            raise ValidationError(f"regex capture group {group!r} does not exist") from exc
        if extracted is None:
            matched = False
    elif matched:
        extracted = match.group(0)

    details: dict[str, Any] = {
        "evaluator": "regex",
        "pattern": pattern,
        "mode": mode,
        "flags": int(compiled_flags),
        "group": group,
        "matched": matched,
        "extracted": extracted,
        "prediction": text,
    }

    if expected is not None:
        if not matched or extracted is None:
            details.update(
                {
                    "score": 0.0,
                    "passed": False,
                    "expected": expected,
                    "normalize": NormalizeConfig.from_mapping(normalize).to_dict(),
                }
            )
            return details
        comparison = exact_match(extracted, expected, normalize=normalize)
        details.update(
            {
                "score": comparison["score"],
                "passed": comparison["passed"],
                "expected": expected,
                "normalized_extracted": comparison["normalized_prediction"],
                "normalized_expected": comparison["normalized_reference"],
                "normalize": comparison["normalize"],
            }
        )
        return details

    details["score"] = 1.0 if matched else 0.0
    details["passed"] = matched
    return details
