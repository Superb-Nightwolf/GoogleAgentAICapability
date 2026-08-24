"""Configuration-only discovery and workflow expansion for many Experiments."""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

from mlops.model_registry.config.config import ConfigurationError, ModelRegistrySourceError


def _experiment_name(value: Any) -> str:
    """Extract one Experiment ID from a high-level SDK object or mapping."""

    if isinstance(value, dict):
        candidate = value.get("name") or value.get("experiment_name") or value.get("resource_name")
    else:
        candidate = getattr(value, "name", None) or getattr(value, "experiment_name", None)
        candidate = candidate or getattr(value, "resource_name", None)
    if not candidate:
        raise ModelRegistrySourceError("discovered Experiment has no usable name")
    return str(candidate).rstrip("/").split("/")[-1]


def _compile(pattern: Any, context: str) -> re.Pattern[str] | None:
    """Compile an optional configured regex with an actionable error."""

    if pattern in (None, ""):
        return None
    if not isinstance(pattern, str):
        raise ConfigurationError(f"{context} must be text or null")
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise ConfigurationError(f"invalid {context}: {exc}") from exc


def discover_experiment_names(
    backend: Any,
    discovery: dict[str, Any],
    configured_names: set[str],
) -> list[str]:
    """Discover exact Experiment names using names, all, or SDK filter mode."""

    if not discovery.get("enabled", False):
        return []
    config = discovery.get("config", {})
    mode = config.get("mode", "configured")
    if mode == "names":
        names = [str(name) for name in config.get("names", [])]
    else:
        sdk_filter = config.get("sdk_filter") if mode in {"all", "filter"} else None
        names = [_experiment_name(item) for item in backend.list_experiments(sdk_filter)]
    include = _compile(config.get("include_name_regex"), "discovery.include_name_regex")
    exclude = _compile(config.get("exclude_name_regex"), "discovery.exclude_name_regex")
    unique = sorted(set(names))
    if include:
        unique = [name for name in unique if include.search(name)]
    if exclude:
        unique = [name for name in unique if not exclude.search(name)]
    if config.get("exclude_configured", True):
        unique = [name for name in unique if name not in configured_names]
    if not unique and not config.get("allow_empty", False):
        raise ModelRegistrySourceError("Experiment discovery returned no names")
    return unique


def expand_discovered_workflows(
    discovery: dict[str, Any], names: list[str]
) -> list[tuple[str, dict[str, Any]]]:
    """Create one isolated workflow from the configured template per Experiment."""

    expanded: list[tuple[str, dict[str, Any]]] = []
    for name in names:
        workflow = deepcopy(discovery["template"])
        workflow["source"]["experiment_name"] = name
        expanded.append((f"discovered::{name}", workflow))
    return expanded
