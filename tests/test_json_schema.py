"""Behavioral tests for structured JSON validation."""

from __future__ import annotations

import pytest

from eval_harness_mini.errors import ValidationError
from eval_harness_mini.json_schema import (
    evaluate_json_schema,
    parse_json_value,
    validate_against_schema,
)

FORECAST_SCHEMA = {
    "type": "object",
    "required": ["city", "unit", "high_c"],
    "additionalProperties": False,
    "properties": {
        "city": {"type": "string", "minLength": 1},
        "unit": {"type": "string", "enum": ["celsius"]},
        "high_c": {"type": "number", "minimum": -90, "maximum": 60},
        "alerts": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    },
}


def test_parse_json_string_and_object() -> None:
    assert parse_json_value('{"a": 1}') == {"a": 1}
    assert parse_json_value({"a": 1}) == {"a": 1}


def test_valid_nested_schema() -> None:
    payload = {
        "city": "Lisbon",
        "unit": "celsius",
        "high_c": 22.5,
        "alerts": ["wind"],
    }
    result = evaluate_json_schema(payload, FORECAST_SCHEMA)
    assert result["passed"] is True
    assert result["errors"] == []


def test_valid_json_string_prediction() -> None:
    raw = '{"city": "Porto", "unit": "celsius", "high_c": 18}'
    result = evaluate_json_schema(raw, FORECAST_SCHEMA)
    assert result["passed"] is True
    assert result["parsed"]["city"] == "Porto"


def test_missing_required_key() -> None:
    result = evaluate_json_schema({"city": "Lisbon", "unit": "celsius"}, FORECAST_SCHEMA)
    assert result["passed"] is False
    assert any("high_c" in error for error in result["errors"])


def test_type_checking_and_enum() -> None:
    result = evaluate_json_schema(
        {"city": "Lisbon", "unit": "fahrenheit", "high_c": "hot"},
        FORECAST_SCHEMA,
    )
    assert result["passed"] is False
    joined = " ".join(result["errors"])
    assert "enum" in joined
    assert "expected type" in joined


def test_numeric_constraints() -> None:
    result = evaluate_json_schema(
        {"city": "Lisbon", "unit": "celsius", "high_c": 99},
        FORECAST_SCHEMA,
    )
    assert result["passed"] is False
    assert any("maximum" in error for error in result["errors"])


def test_nested_array_item_schema() -> None:
    schema = {
        "type": "object",
        "required": ["stops"],
        "properties": {
            "stops": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["name", "km"],
                    "properties": {
                        "name": {"type": "string"},
                        "km": {"type": "number", "minimum": 0},
                    },
                },
            }
        },
    }
    valid = evaluate_json_schema({"stops": [{"name": "Coimbra", "km": 12}]}, schema)
    invalid = evaluate_json_schema({"stops": [{"name": "Coimbra", "km": -1}]}, schema)
    empty = evaluate_json_schema({"stops": []}, schema)
    assert valid["passed"] is True
    assert invalid["passed"] is False
    assert empty["passed"] is False


def test_additional_properties_rejected() -> None:
    result = evaluate_json_schema(
        {"city": "Lisbon", "unit": "celsius", "high_c": 20, "country": "PT"},
        FORECAST_SCHEMA,
    )
    assert result["passed"] is False
    assert any("unexpected key" in error for error in result["errors"])


def test_invalid_json_string() -> None:
    result = evaluate_json_schema("{not json", FORECAST_SCHEMA)
    assert result["passed"] is False
    assert result["parsed"] is None
    assert result["errors"]


def test_boolean_is_not_integer() -> None:
    errors = validate_against_schema(True, {"type": "integer"})
    assert errors
    errors = validate_against_schema(True, {"type": "boolean"})
    assert errors == []


def test_unsupported_schema_key() -> None:
    with pytest.raises(ValidationError):
        evaluate_json_schema({"a": 1}, {"type": "object", "patternProperties": {}})


def test_exclusive_numeric_bounds_and_const() -> None:
    schema = {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1}
    assert validate_against_schema(0.5, schema) == []
    assert validate_against_schema(0, schema)
    assert validate_against_schema("x", {"const": "x"}) == []
    assert validate_against_schema("y", {"const": "x"})
