"""Load the component-first Experiments YAML into its runtime representation."""

from __future__ import annotations

import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from mlops.experiments.config.config import ConfigurationError

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

_DS_FRIENDLY_DEFAULTS: dict[str, Any] = {
    "application_logging": {
        "level": "INFO",
        "format": "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        "date_format": "%Y-%m-%d %H:%M:%S",
    },
    "vertex_ai": {"location": "us-central1", "metadata_store_id": "default"},
    "execution": {
        "environment": "dev",
        "continue_on_experiment_failure": False,
        "continue_on_run_failure": False,
        "max_experiments": 1000,
        "max_total_runs": 100000,
        "write_production_outputs": True,
        "run_id": None,
    },
    "artifacts": {
        "root_uri": "./artifacts",
        "model_artifacts_subdir": "model-artifacts",
        "champions_subdir": "champions",
    },
    "experiment_defaults": {
        "description": "Generic configuration-driven model comparison",
        "create_if_missing": True,
        "reuse_if_exists": True,
        # Vertex treats omitted/None as permission to create/use its default
        # hosted TensorBoard. False is the only explicit opt-out.
        "tensorboard_resource": False,
    },
    "run_defaults": {
        "append_timestamp": True,
        "reuse_if_exists": False,
        "tensorboard_resource": None,
        "run_naming": {
            "components": ["use_case", "model_family", "iteration"],
            "append_timestamp": True,
            "max_length": 128,
        },
    },
    "logging_defaults": {
        "autolog": {"enabled": False, "disable_after_training": True},
        "params": True,
        "metrics": True,
        "classification": {"enabled": False, "display_name": "classification-metrics"},
        "time_series": {"enabled": False},
        "model": {
            "enabled": True,
            "strategy": "auto",
            "serializer": "cloudpickle",
            "fallback_to_artifact": True,
            "input_example_enabled": False,
        },
    },
    "selection_defaults": {
        "enabled": True,
        "top_n": 5,
        "include_time_series": False,
        "completed_runs_only": True,
        "mark_champion": True,
        "stage_param_key": "selection.stage",
        "champion_value": "champion",
        "challenger_value": "challenger",
        "write_manifest": True,
        "manifest_uri": None,
        "refresh_attempts": 3,
        "refresh_delay_seconds": 2,
        "fail_on_error": False,
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings without mutating either input.

    Values from ``override`` win. Lists and scalar values are replaced rather
    than concatenated, which keeps YAML behavior predictable.
    """

    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _substitute_string(value: str, environment: dict[str, str]) -> str:
    """Resolve ``${NAME}`` and ``${NAME:-default}`` expressions."""

    def replace(match: re.Match[str]) -> str:
        """Resolve one matched environment expression or raise an error."""

        name, default = match.group(1), match.group(2)
        if name in environment and environment[name] != "":
            return environment[name]
        if default is not None:
            return default
        raise ConfigurationError(f"environment variable '{name}' is required")

    return _ENV_PATTERN.sub(replace, value)


def substitute_environment(value: Any, environment: dict[str, str] | None = None) -> Any:
    """Recursively substitute environment expressions in a YAML value."""

    env = dict(os.environ if environment is None else environment)
    if isinstance(value, str):
        return _substitute_string(value, env)
    if isinstance(value, list):
        return [substitute_environment(item, env) for item in value]
    if isinstance(value, dict):
        return {key: substitute_environment(item, env) for key, item in value.items()}
    return value


def _apply_experiment_defaults(config: dict[str, Any]) -> dict[str, Any]:
    """Merge global default blocks into every experiment definition."""

    result = deepcopy(config)
    defaults: dict[str, Any] = {}
    defaults = deep_merge(defaults, result.get("experiment_defaults", {}))
    run_defaults = deepcopy(result.get("run_defaults", {}))
    # Experiment and run lifecycle settings intentionally keep distinct keys.
    if "reuse_if_exists" in run_defaults:
        defaults["run_reuse_if_exists"] = run_defaults.pop("reuse_if_exists")
    if "tensorboard_resource" in run_defaults:
        defaults["run_tensorboard_resource"] = run_defaults.pop("tensorboard_resource")
    defaults = deep_merge(defaults, run_defaults)
    defaults["logging"] = deepcopy(result.get("logging_defaults", {}))
    defaults["selection"] = deepcopy(result.get("selection_defaults", {}))
    artifact_defaults = result.get("artifacts", {})
    experiments = {}
    for key, definition in result.get("experiments", {}).items():
        resolved = deep_merge(defaults, definition)
        if artifact_defaults:
            resolved["artifacts"] = deep_merge(artifact_defaults, definition.get("artifacts", {}))
        experiments[key] = resolved
    result["experiments"] = experiments
    return result


def _resolve_component(value: Any, context: str) -> dict[str, Any]:
    """Merge one readable ``mandatory``/``optional`` component section."""

    if not isinstance(value, dict):
        raise ConfigurationError(f"{context} must be a mapping")
    enabled = value.get("enabled", True)
    mandatory = value.get("mandatory", {})
    optional = value.get("optional", {})
    if not isinstance(enabled, bool):
        raise ConfigurationError(f"{context}.enabled must be boolean")
    if not isinstance(mandatory, dict) or not isinstance(optional, dict):
        raise ConfigurationError(f"{context}.mandatory and {context}.optional must be mappings")
    resolved = deep_merge(optional, mandatory)
    resolved["enabled"] = enabled
    return resolved


def _normalize_public_config(parsed: dict[str, Any]) -> dict[str, Any]:
    """Normalize the only supported public hierarchy under ``experiments``."""

    if "required" in parsed or "optional" in parsed:
        raise ConfigurationError(
            "top-level required/optional blocks are no longer supported; use "
            "experiments.mandatory and experiments.optional"
        )
    component = parsed.get("experiments")
    resolved = _resolve_component(component, "experiments")
    if "project_id" in resolved:
        simple = deepcopy(_DS_FRIENDLY_DEFAULTS)
        simple["enabled"] = resolved.pop("enabled")
        use_tensorboard = resolved.pop("use_tensorboard", False)
        if not isinstance(use_tensorboard, bool):
            raise ConfigurationError("experiments.optional.use_tensorboard must be boolean")
        simple["experiment_defaults"]["tensorboard_resource"] = use_tensorboard
        simple["vertex_ai"] = deep_merge(
            simple["vertex_ai"],
            {
                "project_id": resolved.pop("project_id"),
                "staging_bucket": resolved.pop("staging_bucket"),
                "location": resolved.pop("location", simple["vertex_ai"]["location"]),
            },
        )
        simple["execution"] = deep_merge(
            simple["execution"],
            {
                "environment": resolved.pop("environment", "dev"),
                "continue_on_experiment_failure": not resolved.pop("stop_on_error", True),
                "continue_on_run_failure": not resolved.pop("stop_on_run_error", True),
                "max_experiments": resolved.pop("max_models", 1000),
                "max_total_runs": resolved.pop("max_total_runs", 100000),
                "write_production_outputs": resolved.pop("write_model_outputs", True),
                "run_id": resolved.pop("run_id", None),
            },
        )
        simple["artifacts"]["root_uri"] = resolved.pop("artifact_location", "./artifacts")
        simple["application_logging"]["level"] = resolved.pop("log_level", "INFO")
        resolved = simple
    models = component.get("models", {})
    if not isinstance(models, dict):
        raise ConfigurationError("experiments.models must be a mapping")
    normalized_models: dict[str, Any] = {}
    for key, model in models.items():
        model_value = _resolve_component(model, f"experiments.models.{key}")
        if "experiment_name" in model_value:
            log_strategy = model_value.pop("model_logging", "auto")
            metric_goal = model_value.pop("metric_goal", "minimize")
            integration = model_value.pop("integration")
            experiment_name = model_value.pop("experiment_name")
            model_value = {
                "enabled": model_value.pop("enabled"),
                "name": experiment_name,
                "adapter": "generic_adapter",
                "framework": model_value.pop("framework", None),
                "model_family": model_value.pop("model_family", "model"),
                "use_case": model_value.pop("use_case", experiment_name),
                "scope": model_value.pop("scope", "default"),
                "iterations": model_value.pop("run_count", None),
                "model_artifact_id": model_value.pop("artifact_name", experiment_name),
                "selection_metric": model_value.pop("selection_metric", None),
                "selection_direction": metric_goal,
                "adapter_config": {
                    "catalog_path": model_value.pop(
                        "adapter_catalog", "src/experiment_adapters/config.yaml"
                    ),
                    "integration_key": integration,
                    "integration_overrides": model_value.pop("integration_changes", {}),
                    "model_overrides": model_value.pop("training_changes", {}),
                },
                "logging": {
                    "model": {
                        "enabled": log_strategy != "none",
                        "strategy": "auto" if log_strategy == "none" else log_strategy,
                    }
                },
                "selection": {"enabled": model_value.pop("select_best_run", True)},
                "run_naming": {
                    "components": model_value.pop(
                        "run_name_fields", ["use_case", "model_family", "iteration"]
                    )
                },
                **model_value,
            }
        normalized_models[key] = model_value
    resolved["experiments"] = normalized_models
    return resolved


def load_config(path: str | Path, environment: dict[str, str] | None = None) -> dict[str, Any]:
    """Load and resolve a component-first Experiments capability YAML file."""

    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigurationError(f"configuration file does not exist: {config_path}")
    try:
        parsed = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ConfigurationError("configuration root must be a mapping")
    normalized = _normalize_public_config(parsed)
    return _apply_experiment_defaults(substitute_environment(normalized, environment))
