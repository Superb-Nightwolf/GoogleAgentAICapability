"""Generic construction of Vertex-safe Experiment and ExperimentRun names."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any


def sanitize_resource_id(
    value: str,
    max_length: int = 128,
    *,
    fallback: str = "resource",
    prefix_if_digit: str | None = None,
) -> str:
    """Convert a value to a conservative Vertex-safe resource identifier.

    Args:
        value: Human-readable source value.
        max_length: Maximum returned length; must be positive.
        fallback: Value used when sanitization removes all characters.
        prefix_if_digit: Optional prefix for identifiers beginning with a digit.

    Returns:
        Lowercase text containing only letters, digits, and hyphens.
    """

    if max_length < 1:
        raise ValueError("max_length must be positive")
    sanitized = re.sub(r"[^a-z0-9-]+", "-", str(value).lower()).strip("-")
    sanitized = re.sub(r"-+", "-", sanitized)
    if not sanitized:
        sanitized = re.sub(r"[^a-z0-9-]+", "-", fallback.lower()).strip("-") or "resource"
    if sanitized[0].isdigit() and prefix_if_digit:
        sanitized = f"{sanitize_resource_id(prefix_if_digit, max_length=max_length)}-{sanitized}"
    return sanitized[:max_length].rstrip("-") or "resource"[:max_length]


def _component_value(name: str, prepared: dict[str, Any], experiment: dict[str, Any]) -> Any:
    """Resolve a naming component from prepared input, then experiment config."""

    if name in prepared:
        value = prepared[name]
    else:
        value = experiment.get(name)
    if value is None:
        return None
    if name == "iteration" and isinstance(value, int):
        return f"iter-{value:02d}"
    return value


def build_run_name(
    experiment_config: dict[str, Any],
    prepared: dict[str, Any],
    *,
    now: datetime | None = None,
) -> str:
    """Build one run name from configured, business-agnostic components.

    Missing components are omitted. When every component is missing, the
    experiment's configured run name or experiment name is used.
    """

    naming = experiment_config.get("run_naming", {})
    components = naming.get("components", ["use_case", "model_family", "scope", "iteration", "entity"])
    values = [_component_value(str(component), prepared, experiment_config) for component in components]
    parts = [str(value) for value in values if value not in (None, "")]
    if not parts:
        parts.append(str(experiment_config.get("run_name") or experiment_config.get("name") or "run"))
    if naming.get("append_timestamp", experiment_config.get("append_timestamp", True)):
        current = now or datetime.now(timezone.utc)
        parts.append(current.strftime("%Y%m%d-%H%M%S"))
    return sanitize_resource_id("-".join(parts), max_length=int(naming.get("max_length", 128)))

