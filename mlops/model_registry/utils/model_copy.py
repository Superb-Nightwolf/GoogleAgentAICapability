"""Optional high-level registered-model copy operation."""

from __future__ import annotations

from typing import Any

from mlops.model_registry.utils.model_queries import model_properties


def copy_if_enabled(backend: Any, model: Any, config: dict[str, Any]) -> dict[str, Any] | None:
    """Copy a model only when explicitly enabled and return normalized properties."""

    if not config.get("enabled", False):
        return None
    if not config.get("destination_location"):
        raise ValueError("copy.destination_location is required when copy is enabled")
    if config.get("destination_model_id") and config.get("destination_parent_model"):
        raise ValueError("copy cannot set both destination_model_id and destination_parent_model")
    return model_properties(backend.copy_model(model, config))
