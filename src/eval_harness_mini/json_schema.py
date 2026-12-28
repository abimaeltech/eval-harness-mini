"""Structured JSON parsing and nested schema validation."""

from __future__ import annotations

import json
import math
from typing import Any

from eval_harness_mini.errors import ValidationError

_SUPPORTED_TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}
_SCHEMA_KEYS = {
    "type",
    "required",
    "properties",
    "additionalProperties",
    "items",
    "enum",
    "const",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "minProperties",
    "maxProperties",
}


def parse_json_value(value: Any) -> Any:
    """Parse a JSON string, or return an already-decoded JSON value."""

    if value is None or isinstance(value, (dict, list, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError("JSON numeric values must be finite")
        return value
    if not isinstance(value, str):
        raise ValidationError(
            f"JSON prediction must be a string or decoded value, got {type(value).__name__}"
        )
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValidationError(
            f"invalid JSON: {exc.msg} at line {exc.lineno} column {exc.colno}"
        ) from exc
    return parsed


def _json_type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _matches_type(value: Any, expected: str) -> bool:
    actual = _json_type_name(value)
    if expected == "number":
        return actual in {"number", "integer"}
    return actual == expected


def _check_schema_shape(schema: Any, path: str) -> dict[str, Any]:
    if not isinstance(schema, dict):
        raise ValidationError(f"schema at {path} must be an object")
    unknown = set(schema) - _SCHEMA_KEYS
    if unknown:
        raise ValidationError(f"unsupported schema keys at {path}: {sorted(unknown)}")
    if "type" in schema:
        declared = schema["type"]
        types = declared if isinstance(declared, list) else [declared]
        if not types or any(item not in _SUPPORTED_TYPES for item in types):
            raise ValidationError(f"invalid schema type at {path}: {declared!r}")
    if "required" in schema and (
        not isinstance(schema["required"], list)
        or any(not isinstance(key, str) for key in schema["required"])
    ):
        raise ValidationError(f"schema.required at {path} must be a list of strings")
    if "properties" in schema and not isinstance(schema["properties"], dict):
        raise ValidationError(f"schema.properties at {path} must be an object")
    if "enum" in schema and not isinstance(schema["enum"], list):
        raise ValidationError(f"schema.enum at {path} must be a list")
    return schema


def _numeric_constraint(schema: dict[str, Any], key: str, path: str) -> float | None:
    if key not in schema:
        return None
    value = schema[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"schema.{key} at {path} must be a number")
    return float(value)


def _int_constraint(schema: dict[str, Any], key: str, path: str) -> int | None:
    if key not in schema:
        return None
    value = schema[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValidationError(f"schema.{key} at {path} must be a non-negative integer")
    return value


def validate_against_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Return a list of validation error messages. Empty means the value is valid."""

    schema = _check_schema_shape(schema, path)
    errors: list[str] = []

    if "type" in schema:
        declared = schema["type"]
        types = declared if isinstance(declared, list) else [declared]
        if not any(_matches_type(value, item) for item in types):
            errors.append(f"{path}: expected type {declared!r}, got {_json_type_name(value)}")
            return errors

    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {value!r}")

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value {value!r} is not in enum {schema['enum']!r}")

    if isinstance(value, str):
        min_length = _int_constraint(schema, "minLength", path)
        max_length = _int_constraint(schema, "maxLength", path)
        if min_length is not None and len(value) < min_length:
            errors.append(f"{path}: string length {len(value)} < minLength {min_length}")
        if max_length is not None and len(value) > max_length:
            errors.append(f"{path}: string length {len(value)} > maxLength {max_length}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = _numeric_constraint(schema, "minimum", path)
        maximum = _numeric_constraint(schema, "maximum", path)
        exclusive_minimum = _numeric_constraint(schema, "exclusiveMinimum", path)
        exclusive_maximum = _numeric_constraint(schema, "exclusiveMaximum", path)
        numeric = float(value)
        if minimum is not None and numeric < minimum:
            errors.append(f"{path}: {numeric} < minimum {minimum}")
        if maximum is not None and numeric > maximum:
            errors.append(f"{path}: {numeric} > maximum {maximum}")
        if exclusive_minimum is not None and numeric <= exclusive_minimum:
            errors.append(f"{path}: {numeric} <= exclusiveMinimum {exclusive_minimum}")
        if exclusive_maximum is not None and numeric >= exclusive_maximum:
            errors.append(f"{path}: {numeric} >= exclusiveMaximum {exclusive_maximum}")

    if isinstance(value, list):
        min_items = _int_constraint(schema, "minItems", path)
        max_items = _int_constraint(schema, "maxItems", path)
        if min_items is not None and len(value) < min_items:
            errors.append(f"{path}: array length {len(value)} < minItems {min_items}")
        if max_items is not None and len(value) > max_items:
            errors.append(f"{path}: array length {len(value)} > maxItems {max_items}")
        if "items" in schema:
            item_schema = schema["items"]
            for index, item in enumerate(value):
                errors.extend(validate_against_schema(item, item_schema, f"{path}[{index}]"))

    if isinstance(value, dict):
        min_properties = _int_constraint(schema, "minProperties", path)
        max_properties = _int_constraint(schema, "maxProperties", path)
        if min_properties is not None and len(value) < min_properties:
            errors.append(
                f"{path}: object has {len(value)} properties < minProperties {min_properties}"
            )
        if max_properties is not None and len(value) > max_properties:
            errors.append(
                f"{path}: object has {len(value)} properties > maxProperties {max_properties}"
            )
        required = schema.get("required", [])
        for key in required:
            if key not in value:
                errors.append(f"{path}: missing required key {key!r}")
        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties", True)
        if not isinstance(additional, (bool, dict)):
            raise ValidationError(
                f"schema.additionalProperties at {path} must be a boolean or schema"
            )
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if key in properties:
                errors.extend(validate_against_schema(child, properties[key], child_path))
            elif additional is False:
                errors.append(f"{path}: unexpected key {key!r}")
            elif isinstance(additional, dict):
                errors.extend(validate_against_schema(child, additional, child_path))

    return errors


def evaluate_json_schema(prediction: Any, schema: dict[str, Any]) -> dict[str, Any]:
    """Parse ``prediction`` as JSON and validate it against ``schema``."""

    if not isinstance(schema, dict):
        raise ValidationError("json_schema evaluator requires a schema object")
    _check_schema_shape(schema, "$")

    parse_error: str | None = None
    parsed: Any = None
    try:
        parsed = parse_json_value(prediction)
    except ValidationError as exc:
        parse_error = str(exc)

    if parse_error is not None:
        return {
            "evaluator": "json_schema",
            "score": 0.0,
            "passed": False,
            "parsed": None,
            "errors": [parse_error],
        }

    errors = validate_against_schema(parsed, schema)
    passed = len(errors) == 0
    return {
        "evaluator": "json_schema",
        "score": 1.0 if passed else 0.0,
        "passed": passed,
        "parsed": parsed,
        "errors": errors,
    }
