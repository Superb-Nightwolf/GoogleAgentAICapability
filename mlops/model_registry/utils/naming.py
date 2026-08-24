"""Vertex-safe generic model, alias, and label naming helpers."""

from __future__ import annotations

import re
from typing import Any


def sanitize_model_id(value: Any, max_length: int = 63) -> str:
    """Return a conservative Vertex-safe logical model identifier.

    Args:
        value: Arbitrary identity value.
        max_length: Maximum output length.

    Returns:
        Lowercase identifier beginning with a letter.
    """

    result = re.sub(r"[^a-z0-9_-]+", "-", str(value).lower())
    result = re.sub(r"[-_]{2,}", "-", result).strip("-_") or "model"
    if not result[0].isalpha():
        result = f"model-{result}"
    return result[:max_length].rstrip("-_") or "model"


def sanitize_alias(value: Any, max_length: int = 128) -> str:
    """Return an alias accepted by the high-level Model Registry API."""

    result = re.sub(r"[^A-Za-z0-9-]+", "-", str(value)).strip("-").lower() or "alias"
    if not result[0].isalpha():
        result = f"a-{result}"
    return result[:max_length].rstrip("-") or "alias"


def sanitize_label(value: Any, *, key: bool = False) -> str:
    """Normalize a configured label key/value to Vertex's 64-character limits."""

    result = re.sub(r"[^a-z0-9_-]+", "-", str(value).lower()).strip("-_")
    result = result[:64].rstrip("-_")
    if key and result and not result[0].isalpha():
        result = f"k-{result}"[:64]
    return result or ("label" if key else "unknown")


def sanitize_labels(labels: dict[str, Any]) -> dict[str, str]:
    """Normalize a configured label mapping with deterministic last-value wins."""

    return {sanitize_label(k, key=True): sanitize_label(v) for k, v in labels.items()}
