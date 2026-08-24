"""Validation and sanitization of values sent to Vertex APIs."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


def to_vertex_value(value: Any) -> str | int | float | bool:
    """Convert a parameter value into a scalar accepted by Vertex.

    Args:
        value: Arbitrary adapter-provided value.

    Returns:
        A scalar. Structured values are represented with a stable string form.

    Raises:
        ValueError: If a floating-point value is not finite.
    """

    if value is None:
        return "null"
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("parameter values must be finite")
        return value
    if isinstance(value, str):
        return value
    return str(value)


def sanitize_params(values: Mapping[str, Any]) -> dict[str, str | int | float | bool]:
    """Return non-empty parameter keys with Vertex-compatible scalar values."""

    sanitized: dict[str, str | int | float | bool] = {}
    for key, value in values.items():
        normalized_key = str(key).strip()
        if not normalized_key:
            raise ValueError("parameter keys cannot be empty")
        sanitized[normalized_key] = to_vertex_value(value)
    return sanitized


def sanitize_metrics(values: Mapping[str, Any]) -> dict[str, float]:
    """Return finite numeric metrics ready for Vertex metric logging.

    Boolean values are rejected even though Python considers them integers.
    """

    sanitized: dict[str, float] = {}
    for key, value in values.items():
        normalized_key = str(key).strip()
        if not normalized_key:
            raise ValueError("metric keys cannot be empty")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"metric '{normalized_key}' must be numeric")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"metric '{normalized_key}' must be finite")
        sanitized[normalized_key] = number
    return sanitized

