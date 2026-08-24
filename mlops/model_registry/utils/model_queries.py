"""Normalized model retrieval, listing, properties, and metadata updates."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any


def _json_value(value: Any) -> Any:
    """Normalize common SDK values for JSON-friendly results."""

    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return str(value)


def model_properties(model: Any) -> dict[str, Any]:
    """Return useful normalized model/version properties rather than raw SDK only."""

    fields = (
        "name",
        "resource_name",
        "versioned_resource_name",
        "display_name",
        "description",
        "labels",
        "uri",
        "version_id",
        "version_aliases",
        "version_description",
        "create_time",
        "update_time",
        "version_create_time",
        "version_update_time",
    )
    properties = {field: _json_value(getattr(model, field, None)) for field in fields}
    resource_name = properties.get("resource_name") or properties.get("name")
    properties["model_id"] = str(resource_name).split("/")[-1].split("@")[0] if resource_name else None
    gca_resource = getattr(model, "gca_resource", None)
    properties["artifact_uri"] = properties.get("uri") or _json_value(
        getattr(gca_resource, "artifact_uri", None)
    )
    return properties


def list_registered_models(backend: Any, config: dict[str, Any]) -> list[dict[str, Any]]:
    """List models using configured SDK filter and ordering."""

    models = backend.list_models(filter=config.get("filter"), order_by=config.get("order_by"))
    return [model_properties(model) for model in models]


def retrieve_model(backend: Any, model_name: str, version: str | None = None) -> tuple[Any, dict[str, Any]]:
    """Retrieve a default, version-ID, or alias target and normalized properties."""

    model = backend.get_model(model_name, version)
    return model, model_properties(model)


def update_model_metadata(backend: Any, model: Any, config: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Update only explicitly configured model metadata and return properties."""

    updated = backend.update_model(model, config)
    return updated, model_properties(updated)
