"""Configuration-driven logical model identity derivation."""

from __future__ import annotations

from typing import Any

from mlops.model_registry.utils.naming import sanitize_model_id
from mlops.model_registry.utils.types import ModelIdentity, ModelSource


def _first_value(source: ModelSource, spec: dict[str, Any]) -> Any:
    """Resolve the first non-empty configured parameter/metadata value."""

    combined = {**source.metadata, **source.params}
    for key in spec.get("parameter_keys", []):
        value = combined.get(key)
        if value not in (None, ""):
            return value
    return spec.get("fallback")


def _transform(value: Any, transforms: list[dict[str, Any]], fields: dict[str, str]) -> str:
    """Apply generic, ordered identity transforms."""

    result = "" if value is None else str(value)
    for transform in transforms:
        kind = transform.get("type")
        operand = transform.get("value")
        if "value_from_field" in transform:
            operand = fields.get(str(transform["value_from_field"]), "")
        if kind == "lowercase":
            result = result.lower()
        elif kind == "strip":
            result = result.strip()
        elif kind == "sanitize":
            result = sanitize_model_id(result)
        elif kind == "remove_prefix" and operand and result.startswith(str(operand)):
            result = result[len(str(operand)) :]
        elif kind == "remove_suffix" and operand and result.endswith(str(operand)):
            result = result[: -len(str(operand))]
        elif kind == "default" and not result:
            result = str(operand or "")
        elif kind not in {"lowercase", "strip", "sanitize", "remove_prefix", "remove_suffix", "default"}:
            raise ValueError(f"unsupported identity transform '{kind}'")
    return result


def derive_model_identity(config: dict[str, Any], source: ModelSource) -> ModelIdentity:
    """Resolve arbitrary identity fields and render stable configured templates.

    Args:
        config: Workflow identity mapping.
        source: Normalized source containing run/external metadata.

    Returns:
        Stable model ID, human display name, and resolved fields.

    Raises:
        ValueError: If a field/template cannot be resolved.
    """

    fields: dict[str, str] = {}
    for name, raw_spec in config.get("fields", {}).items():
        spec = raw_spec if isinstance(raw_spec, dict) else {"fallback": raw_spec}
        value = _transform(_first_value(source, spec), spec.get("transforms", []), fields)
        if not value:
            raise ValueError(f"identity field '{name}' could not be resolved")
        fields[name] = value
    try:
        raw_id = str(config["model_id_template"]).format_map(fields)
        display_name = str(config.get("display_name_template", config["model_id_template"])).format_map(fields)
    except KeyError as exc:
        raise ValueError(f"identity template references unresolved field '{exc.args[0]}'") from exc
    return ModelIdentity(sanitize_model_id(raw_id), display_name[:128], fields)
