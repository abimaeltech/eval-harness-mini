"""Text normalization used by exact-match and related evaluators."""

from __future__ import annotations

import re
import string
from dataclasses import asdict, dataclass
from typing import Any

from eval_harness_mini.errors import ValidationError

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


@dataclass(frozen=True)
class NormalizeConfig:
    """Configurable exact-match normalization flags.

    All flags default to a conservative strip-only policy so callers opt in
    to more aggressive canonicalization.
    """

    strip: bool = True
    lowercase: bool = False
    collapse_whitespace: bool = False
    remove_punctuation: bool = False

    @classmethod
    def from_mapping(cls, value: Any | None) -> NormalizeConfig:
        if value is None:
            return cls()
        if isinstance(value, NormalizeConfig):
            return value
        if not isinstance(value, dict):
            raise ValidationError("normalize must be an object of boolean flags")
        allowed = {"strip", "lowercase", "collapse_whitespace", "remove_punctuation"}
        unknown = set(value) - allowed
        if unknown:
            raise ValidationError(f"unknown normalize flags: {sorted(unknown)}")
        kwargs: dict[str, bool] = {}
        for key in allowed:
            if key in value:
                flag = value[key]
                if not isinstance(flag, bool):
                    raise ValidationError(f"normalize.{key} must be a boolean")
                kwargs[key] = flag
        return cls(**kwargs)

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)


def normalize_text(text: Any, config: NormalizeConfig | None = None) -> str:
    """Return a normalized string according to ``config``.

    Non-string values are converted with ``str()`` after rejecting ``None``.
    """

    if text is None:
        raise ValidationError("cannot normalize a null value")
    if not isinstance(text, str):
        text = str(text)
    cfg = config or NormalizeConfig()
    result = text
    if cfg.remove_punctuation:
        result = result.translate(_PUNCT_TABLE)
    if cfg.collapse_whitespace:
        result = _WHITESPACE_RE.sub(" ", result)
    if cfg.strip:
        result = result.strip()
    if cfg.lowercase:
        result = result.lower()
    return result
