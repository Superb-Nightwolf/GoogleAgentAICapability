"""Conversion helpers for Vertex AI parameter and metric values."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping


def to_scalar(value: Any) -> float | int | str:
    """Convert a common Python or NumPy value to a Vertex-supported scalar.

    Args:
        value: Value to normalize.

    Returns:
        A float, integer, or string suitable for experiment logging.
    """
    if hasattr(value, "item") and callable(value.item):
        try:
            value = value.item()
        except (ValueError, TypeError):
            pass
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if value is None:
        return "null"
    return str(value)


def flatten_mapping(
    values: Mapping[str, Any], prefix: str = "", separator: str = "."
) -> Dict[str, float | int | str]:
    """Flatten nested values for ``log_params`` or ``log_metrics``.

    Args:
        values: Potentially nested mapping.
        prefix: Prefix applied during recursive calls.
        separator: Separator used between nested key components.

    Returns:
        A flat mapping of scalar values.
    """
    flattened: Dict[str, float | int | str] = {}
    for key, value in values.items():
        output_key = f"{prefix}{separator}{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flattened.update(flatten_mapping(value, output_key, separator))
        else:
            flattened[output_key] = to_scalar(value)
    return flattened
