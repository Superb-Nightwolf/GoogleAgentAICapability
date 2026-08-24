"""Fail-fast validation for fully resolved Model Registry configuration."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from mlops.model_registry.config.config import ConfigurationError

_SOURCE_TYPES = {"experiment", "external"}
_SELECTION_MODES = {"completed_runs", "champion", "specific_run"}
_INPUT_MODES = {"artifact_uri", "local_path", "python_loader"}
_VERSION_MODES = {"auto", "new_model", "new_version"}
_DIRECTIONS = {"minimize", "maximize"}
_SERIALIZERS = {"cloudpickle", "pickle", "joblib"}
_DISCOVERY_MODES = {"configured", "names", "all", "filter"}


def _mapping(value: Any, context: str) -> dict[str, Any]:
    """Require and return a mapping value."""

    if not isinstance(value, dict):
        raise ConfigurationError(f"{context} must be a mapping")
    return value


def _text(value: Any, context: str) -> str:
    """Require and return non-empty text."""

    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{context} must be non-empty text")
    return value


def validate_workflow(key: str, workflow: dict[str, Any]) -> None:
    """Validate one merged registration workflow before any SDK call.

    Args:
        key: Configuration workflow key.
        workflow: Fully defaulted workflow mapping.

    Raises:
        ConfigurationError: For missing, contradictory, or unsafe options.
    """

    context = f"registry workflow '{key}'"
    _mapping(workflow, context)
    for flag in ("enabled", "continue_on_source_failure"):
        if flag in workflow and not isinstance(workflow[flag], bool):
            raise ConfigurationError(f"{context} {flag} must be boolean")
    source = _mapping(workflow.get("source"), f"{context} source")
    source_type = source.get("type")
    if source_type not in _SOURCE_TYPES:
        raise ConfigurationError(f"{context} source.type must be experiment or external")
    if source_type == "experiment":
        _text(source.get("experiment_name"), f"{context} source.experiment_name")
        selection = _mapping(source.get("selection", {}), f"{context} source.selection")
        mode = selection.get("mode", "completed_runs")
        if mode not in _SELECTION_MODES:
            raise ConfigurationError(f"{context} has invalid selection mode '{mode}'")
        if mode == "specific_run":
            _text(selection.get("run_name"), f"{context} specific_run run_name")
        if mode == "champion":
            _text(selection.get("stage_param_key"), f"{context} champion stage_param_key")
            if selection.get("allow_metric_fallback", False):
                _text(selection.get("selection_metric"), f"{context} champion selection_metric")
                if selection.get("selection_direction") not in _DIRECTIONS:
                    raise ConfigurationError(f"{context} champion selection_direction must be minimize or maximize")
        max_runs = selection.get("max_runs")
        if max_runs is not None and (isinstance(max_runs, bool) or not isinstance(max_runs, int) or max_runs < 1):
            raise ConfigurationError(f"{context} selection.max_runs must be a positive integer or null")
    else:
        _text(source.get("source_id"), f"{context} external source_id")
        _text(source.get("framework"), f"{context} external framework")
        external_input = _mapping(source.get("input"), f"{context} external input")
        mode = external_input.get("mode")
        if mode not in _INPUT_MODES:
            raise ConfigurationError(f"{context} external input.mode must be artifact_uri, local_path, or python_loader")
        if mode == "artifact_uri":
            _text(external_input.get("artifact_uri"), f"{context} external artifact_uri")
        elif mode == "local_path":
            _text(external_input.get("local_path"), f"{context} external local_path")
        else:
            loader = _mapping(external_input.get("loader"), f"{context} external loader")
            _text(loader.get("module"), f"{context} loader.module")
            _text(loader.get("function"), f"{context} loader.function")
            if not isinstance(loader.get("kwargs", {}), dict):
                raise ConfigurationError(f"{context} loader.kwargs must be a mapping")
    identity = _mapping(workflow.get("identity"), f"{context} identity")
    fields = _mapping(identity.get("fields"), f"{context} identity.fields")
    if not fields:
        raise ConfigurationError(f"{context} identity.fields cannot be empty")
    _text(identity.get("model_id_template"), f"{context} identity.model_id_template")
    _text(identity.get("display_name_template"), f"{context} identity.display_name_template")
    versioning = _mapping(workflow.get("versioning", {}), f"{context} versioning")
    if versioning.get("mode", "auto") not in _VERSION_MODES:
        raise ConfigurationError(f"{context} versioning.mode must be auto, new_model, or new_version")
    if not isinstance(versioning.get("is_default_version", True), bool):
        raise ConfigurationError(f"{context} versioning.is_default_version must be boolean")
    aliases = versioning.get("version_aliases", [])
    if not isinstance(aliases, list) or any(not isinstance(item, str) or not item.strip() for item in aliases):
        raise ConfigurationError(f"{context} versioning.version_aliases must contain non-empty strings")
    idempotency = _mapping(versioning.get("idempotency", {}), f"{context} versioning.idempotency")
    for flag in ("enabled", "skip_if_already_registered"):
        if flag in idempotency and not isinstance(idempotency[flag], bool):
            raise ConfigurationError(f"{context} idempotency.{flag} must be boolean")
    upload = _mapping(workflow.get("upload", {}), f"{context} upload")
    if upload.get("serializer", "cloudpickle") not in _SERIALIZERS:
        raise ConfigurationError(f"{context} upload.serializer must be cloudpickle, pickle, or joblib")
    experiment_source = _mapping(
        workflow.get("experiment_source", {}), f"{context} experiment_source"
    )
    metadata_artifacts = _mapping(
        experiment_source.get("metadata_artifacts", {}),
        f"{context} experiment_source.metadata_artifacts",
    )
    if metadata_artifacts.get("strategy", "artifact_id") not in {"artifact_id", "first"}:
        raise ConfigurationError(
            f"{context} experiment_source.metadata_artifacts.strategy must be artifact_id or first"
        )
    schema_titles = metadata_artifacts.get("schema_titles", ["system.Model"])
    if not isinstance(schema_titles, list) or any(not isinstance(item, str) or not item for item in schema_titles):
        raise ConfigurationError(
            f"{context} experiment_source.metadata_artifacts.schema_titles must contain text"
        )
    external_source = _mapping(workflow.get("external_source", {}), f"{context} external_source")
    external_logging = _mapping(
        external_source.get("logging", {}),
        f"{context} external_source.logging",
    )
    if "enabled" in external_logging and not isinstance(external_logging["enabled"], bool):
        raise ConfigurationError(f"{context} external_source.logging.enabled must be boolean")
    if external_logging.get("enabled", True):
        _text(
            external_logging.get("artifact_id_template", "{model_id}-{source_alias}"),
            f"{context} external_source.logging.artifact_id_template",
        )
        _text(
            external_logging.get("schema_title", "system.Model"),
            f"{context} external_source.logging.schema_title",
        )
        _mapping(external_logging.get("metadata", {}), f"{context} external_source.logging.metadata")


def select_workflow_keys(config: dict[str, Any]) -> list[str]:
    """Resolve enabled workflows using config-only selection.

    Raises:
        ConfigurationError: If selected_workflows contains an unknown key.
    """

    workflows = config["registry_models"]
    selected = config.get("execution", {}).get("selected_workflows")
    if selected is not None:
        if not isinstance(selected, list) or any(not isinstance(k, str) for k in selected):
            raise ConfigurationError("execution.selected_workflows must be a list or null")
        unknown = [key for key in selected if key not in workflows]
        if unknown:
            raise ConfigurationError(f"unknown registry workflow(s): {', '.join(unknown)}")
        return [key for key in selected if workflows[key].get("enabled", False)]
    return [key for key, workflow in workflows.items() if workflow.get("enabled", False)]


def validate_config(config: dict[str, Any]) -> None:
    """Validate shared settings, all workflows, and management operations."""

    if not isinstance(config, dict):
        raise ConfigurationError("configuration must be a mapping")
    if not isinstance(config.get("enabled", True), bool):
        raise ConfigurationError("enabled must be boolean")
    vertex = _mapping(config.get("vertex_ai"), "vertex_ai")
    _text(vertex.get("project_id"), "vertex_ai.project_id")
    _text(vertex.get("location"), "vertex_ai.location")
    registry = _mapping(config.get("registry"), "registry")
    _text(registry.get("artifact_root_uri"), "registry.artifact_root_uri")
    workflows = _mapping(config.get("registry_models"), "registry_models")
    for key, workflow in workflows.items():
        _text(key, "registry workflow key")
        validate_workflow(key, workflow)
    execution = _mapping(config.get("execution", {}), "execution")
    for flag in ("continue_on_workflow_failure",):
        if flag in execution and not isinstance(execution[flag], bool):
            raise ConfigurationError(f"execution.{flag} must be boolean")
    safeguards = _mapping(execution.get("safeguards", {}), "execution.safeguards")
    for key in ("max_experiments", "max_runs_per_experiment", "max_total_registrations", "batch_size"):
        value = safeguards.get(key, 1)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ConfigurationError(f"execution.safeguards.{key} must be a positive integer")
    retry = _mapping(execution.get("retry", {}), "execution.retry")
    attempts = retry.get("max_attempts", 1)
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise ConfigurationError("execution.retry.max_attempts must be a positive integer")
    for key in ("initial_delay_seconds", "max_delay_seconds"):
        value = retry.get(key, 0)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ConfigurationError(f"execution.retry.{key} must be a non-negative number")
    multiplier = retry.get("multiplier", 1)
    if isinstance(multiplier, bool) or not isinstance(multiplier, (int, float)) or multiplier < 1:
        raise ConfigurationError("execution.retry.multiplier must be a number >= 1")
    select_workflow_keys(config)
    discovery = _mapping(config.get("experiment_discovery", {}), "experiment_discovery")
    if not isinstance(discovery.get("enabled", False), bool):
        raise ConfigurationError("experiment_discovery.enabled must be boolean")
    discovery_config = _mapping(discovery.get("config", {}), "experiment_discovery.config")
    mode = discovery_config.get("mode", "configured")
    if mode not in _DISCOVERY_MODES:
        raise ConfigurationError("experiment discovery mode must be configured, names, all, or filter")
    names = discovery_config.get("names", [])
    if not isinstance(names, list) or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ConfigurationError("experiment discovery names must contain non-empty text")
    if mode == "names" and not names:
        raise ConfigurationError("experiment discovery names mode requires at least one name")
    if mode == "filter":
        _text(discovery_config.get("sdk_filter"), "experiment discovery sdk_filter")
    for key in ("include_name_regex", "exclude_name_regex"):
        pattern = discovery_config.get(key)
        if pattern not in (None, ""):
            _text(pattern, f"experiment discovery {key}")
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ConfigurationError(f"invalid experiment discovery {key}: {exc}") from exc
    for key in ("exclude_configured", "allow_empty"):
        if key in discovery_config and not isinstance(discovery_config[key], bool):
            raise ConfigurationError(f"experiment discovery {key} must be boolean")
    if discovery.get("enabled", False):
        validate_workflow("discovered Experiment template", _mapping(discovery.get("template"), "experiment_discovery.template"))
    if not workflows and not discovery.get("enabled", False):
        raise ConfigurationError("enable at least one Registry model or Experiment discovery")
    management = _mapping(config.get("management", {}), "management")
    inspections = management.get("inspect_models", [])
    if not isinstance(inspections, list):
        raise ConfigurationError("management.inspect_models must be a list")
    for index, inspection in enumerate(inspections):
        _mapping(inspection, f"management.inspect_models[{index}]")
        if inspection.get("enabled", False):
            _text(inspection.get("model_name"), f"management.inspect_models[{index}].model_name")
