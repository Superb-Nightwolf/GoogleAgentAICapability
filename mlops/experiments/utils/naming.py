"""Vertex AI resource naming helpers."""

from __future__ import annotations

import re
from datetime import datetime, timezone

_INVALID = re.compile(r"[^a-z0-9_-]+")


def sanitize_resource_id(value: str, max_length: int = 63) -> str:
    """Convert arbitrary text into a valid lowercase Vertex resource ID.

    Args:
        value: Source text.
        max_length: Maximum returned identifier length.

    Returns:
        A lowercase identifier containing only letters, digits, underscores,
        and hyphens.
    """
    result = _INVALID.sub("-", value.lower()).strip("-_")
    if not result:
        result = "resource"
    if result[0].isdigit() or result[0] == "-":
        result = f"r-{result}"
    return result[:max_length].rstrip("-_")


def timestamp_suffix() -> str:
    """Return a UTC timestamp suitable for a Vertex resource name."""
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def build_run_name(base_name: str, append_timestamp: bool) -> str:
    """Build a sanitized experiment-run name.

    Args:
        base_name: User-configured run name.
        append_timestamp: Whether to append a UTC timestamp for uniqueness.

    Returns:
        A Vertex-compatible run identifier.
    """
    name = sanitize_resource_id(
        base_name, max_length=48 if append_timestamp else 63
    )
    if append_timestamp:
        return sanitize_resource_id(f"{name}-{timestamp_suffix()}")
    return name
