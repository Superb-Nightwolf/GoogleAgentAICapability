"""Load component-first Model Registry YAML into a generic runtime mapping."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from mlops.experiments.utils.config_loader import deep_merge, substitute_environment
from mlops.model_registry.config.config import ConfigurationError

_SIMPLE_REGISTRY_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "continue_on_source_failure": False,
    "registration": {"enabled": True},
    "versioning": {
        "mode": "auto",
        "is_default_version": True,
        "version_aliases": ["candidate"],
        "version_description": "Registered from source {source_id}",
        "idempotency": {
            "enabled": True,
            "alias_prefix": "source",
            "skip_if_already_registered": True,
        },
    },
    "metadata": {
        "description": "Configuration-driven Model Registry version",
        "labels": {"source-type": "{source_type}", "framework": "{framework}"},
    },
    "upload": {"sync": True, "serializer": "cloudpickle"},
    "supported_frameworks": {
        "sklearn": {"enabled": True},
        "xgboost": {"enabled": True},
        "tensorflow": {"enabled": True},
    },
    "unsupported_frameworks": {
        "default": {
            "serving_container_image_uri": None,
            "serving_container_predict_route": "/predict",
            "serving_container_health_route": "/health",
            "serving_container_ports": [8080],
            "serving_container_command": None,
            "serving_container_args": None,
            "serving_container_environment_variables": {},
        }
    },
    "experiment_source": {
        "framework": None,
        "strict_framework": False,
        "artifact_uri_param_keys": ["model.uri", "model.artifact_uri", "artifact_uri"],
        "framework_param_keys": ["model.framework", "experiment.framework", "framework"],
        "framework_version_param_keys": ["model.framework_version", "framework_version"],
        "payload_format_param_keys": ["model.payload_format", "payload_format"],
        "serializer_param_keys": ["model.serializer", "serializer"],
        "metadata_artifacts": {
            "strategy": "artifact_id",
            "schema_titles": ["system.Model"],
            "artifact_id_param_keys": ["model.artifact_id"],
        },
        "multiple_models": {"strategy": "error", "artifact_id": None},
    },
    "external_source": {
        "logging": {
            "enabled": True,
            "artifact_id_template": "{model_id}-{source_alias}",
            "schema_title": "system.Model",
            "metadata": {},
        }
    },
    "post_actions": {
        "properties": {"enabled": True},
        "evaluations": {"enabled": False, "evaluation_id": None},
        "metadata_update": {
            "enabled": False,
            "display_name": None,
            "description": None,
            "labels": None,
        },
        "copy": {
            "enabled": False,
            "destination_location": None,
            "destination_model_id": None,
            "destination_parent_model": None,
            "encryption_spec_key_name": None,
        },
    },
}


def _identity(model_name: str) -> dict[str, Any]:
    """Create a stable one-field Registry identity from a friendly model name."""

    return {
        "fields": {
            "model_name": {
                "fallback": model_name,
                "transforms": [{"type": "lowercase"}, {"type": "sanitize"}],
            }
        },
        "model_id_template": "{model_name}",
        "display_name_template": "{model_name}",
    }


def _selection(name: str, values: dict[str, Any]) -> dict[str, Any]:
    """Translate DS-friendly run selection names into runtime selection fields."""

    modes = {"champion": "champion", "all_complete": "completed_runs", "specific": "specific_run"}
    if name not in modes:
        raise ConfigurationError("register_runs must be champion, all_complete, or specific")
    result: dict[str, Any] = {
        "mode": modes[name],
        "stage_param_key": "selection.stage",
        "champion_value": "champion",
        "require_unique_champion": True,
        "allow_metric_fallback": False,
        "latest_per_model_identity": False,
        "max_runs": values.get("max_runs"),
        "allow_empty": values.get("allow_no_runs", False),
    }
    if name == "specific":
        result["run_name"] = values.get("run_name")
    return result


def _apply_registry_defaults(config: dict[str, Any]) -> dict[str, Any]:
    """Merge registry defaults into every workflow without mutating input.

    Args:
        config: Normalized component configuration.

    Returns:
        A copy whose ``registry_models`` are fully resolved.
    """

    result = deepcopy(config)
    defaults = result.get("registry_defaults", {})
    workflows: dict[str, Any] = {}
    for key, workflow in result.get("registry_models", {}).items():
        workflows[key] = deep_merge(defaults, workflow)
    result["registry_models"] = workflows
    return result


def _resolve_component(value: Any, context: str) -> dict[str, Any]:
    """Merge one component's mandatory and optional settings."""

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


def _simple_experiment_approach(
    approach: dict[str, Any], defaults: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Expand the small DS-facing Experiment approach into runtime workflows."""

    settings = _resolve_component(approach, "model_registry.approaches.model_from_experiments")
    approach_enabled = settings.pop("enabled")
    mode = settings.pop("discovery_mode", "configured")
    discovery_modes = {"configured", "names", "all", "filter"}
    if mode not in discovery_modes:
        raise ConfigurationError("discovery_mode must be configured, names, all, or filter")
    selection = _selection(settings.pop("register_runs", "champion"), settings)
    discovery = {
        "enabled": bool(approach_enabled and mode != "configured"),
        "config": {
            "mode": mode,
            "names": settings.pop("experiment_names", []),
            "sdk_filter": settings.pop("vertex_filter", None),
            "include_name_regex": settings.pop("include_names", None),
            "exclude_name_regex": settings.pop("exclude_names", None),
            "exclude_configured": True,
            "allow_empty": settings.pop("allow_no_experiments", False),
        },
    }
    base = deep_merge(defaults, {"source": {"selection": selection}})
    models = approach.get("models", {})
    if not isinstance(models, dict):
        raise ConfigurationError("model_from_experiments.models must be a mapping")
    workflows: dict[str, Any] = {}
    for key, raw_model in models.items():
        model = _resolve_component(raw_model, f"model_from_experiments.models.{key}")
        enabled = model.pop("enabled")
        experiment_name = model.pop("experiment_name")
        model_name = model.pop("registry_model_name", experiment_name)
        per_model_selection = _selection(model.pop("register_runs", selection["mode"]), model) if "register_runs" in model else selection
        for friendly_key in ("max_runs", "allow_no_runs", "run_name"):
            model.pop(friendly_key, None)
        workflow = deep_merge(
            base,
            {
                "enabled": bool(approach_enabled and enabled),
                "source": {
                    "type": "experiment",
                    "experiment_name": experiment_name,
                    "selection": per_model_selection,
                },
                "identity": _identity(model_name),
                "versioning": {"version_aliases": model.pop("aliases", ["candidate"])},
            },
        )
        framework = model.pop("framework", None)
        if framework:
            workflow["experiment_source"]["framework"] = framework
        serving_image = model.pop("serving_image", None)
        if serving_image:
            workflow["supported_frameworks"].setdefault(framework or "default", {})[
                "serving_container_image_uri"
            ] = serving_image
            workflow["unsupported_frameworks"].setdefault(framework or "default", {})[
                "serving_container_image_uri"
            ] = serving_image
        workflows[key] = deep_merge(workflow, model)
    template = deep_merge(
        base,
        {
            "enabled": approach_enabled,
            "source": {"type": "experiment", "experiment_name": "__discovered__"},
            "identity": {
                "fields": {
                    "model_name": {
                        "parameter_keys": ["experiment.name"],
                        "transforms": [{"type": "lowercase"}, {"type": "sanitize"}],
                    }
                },
                "model_id_template": "{model_name}",
                "display_name_template": "{model_name}",
            },
        },
    )
    discovery["template"] = template
    return workflows, discovery


def _simple_external_approach(
    approach: dict[str, Any], defaults: dict[str, Any]
) -> dict[str, Any]:
    """Expand small DS-facing external definitions into runtime workflows."""

    settings = _resolve_component(approach, "model_registry.approaches.model_from_external")
    approach_enabled = settings.pop("enabled")
    models = approach.get("models", {})
    if not isinstance(models, dict):
        raise ConfigurationError("model_from_external.models must be a mapping")
    workflows: dict[str, Any] = {}
    for key, raw_model in models.items():
        model = _resolve_component(raw_model, f"model_from_external.models.{key}")
        enabled = model.pop("enabled")
        model_name = model.pop("registry_model_name")
        input_type = model.pop("input_type", "artifact_uri")
        source_input: dict[str, Any] = {"mode": input_type}
        if input_type == "artifact_uri":
            source_input["artifact_uri"] = model.pop("artifact_uri", None)
        elif input_type == "local_path":
            source_input["local_path"] = model.pop("local_path", None)
        elif input_type == "python_loader":
            source_input["loader"] = {
                "module": model.pop("loader_module", None),
                "function": model.pop("loader_function", None),
                "kwargs": model.pop("loader_arguments", {}),
            }
        for unused_input_key in (
            "artifact_uri",
            "local_path",
            "loader_module",
            "loader_function",
            "loader_arguments",
        ):
            model.pop(unused_input_key, None)
        workflow = deep_merge(
            defaults,
            {
                "enabled": bool(approach_enabled and enabled),
                "source": {
                    "type": "external",
                    "source_id": model.pop("source_id"),
                    "framework": model.pop("framework"),
                    "framework_version": model.pop("framework_version", None),
                    "input": source_input,
                    "params": {},
                },
                "identity": _identity(model_name),
                "versioning": {"version_aliases": model.pop("aliases", ["candidate"])},
            },
        )
        serving_image = model.pop("serving_image", None)
        if serving_image:
            workflow["unsupported_frameworks"]["default"]["serving_container_image_uri"] = serving_image
        workflows[key] = deep_merge(workflow, model)
    return workflows


def _normalize_approach(
    approach: Any,
    context: str,
    registry_defaults: dict[str, Any],
    source_type: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Normalize configured models and optional discovery for one source approach."""

    approach_resolved = _resolve_component(approach, context)
    approach_enabled = approach_resolved.pop("enabled")
    approach_defaults = approach_resolved.pop("defaults", {})
    if not isinstance(approach_defaults, dict):
        raise ConfigurationError(f"{context}.optional.defaults must be a mapping")
    base = deep_merge(registry_defaults, approach_defaults)
    models = approach.get("models", {})
    if not isinstance(models, dict):
        raise ConfigurationError(f"{context}.models must be a mapping")
    workflows: dict[str, Any] = {}
    for key, model in models.items():
        resolved_model = _resolve_component(model, f"{context}.models.{key}")
        model_enabled = resolved_model.pop("enabled")
        workflow = deep_merge(base, resolved_model)
        workflow["enabled"] = bool(approach_enabled and model_enabled)
        source = workflow.get("source", {})
        if not isinstance(source, dict):
            raise ConfigurationError(f"{context}.models.{key}.mandatory.source must be a mapping")
        source["type"] = source_type
        workflow["source"] = source
        workflows[key] = workflow
    discovery: dict[str, Any] = {}
    if source_type == "experiment":
        discovery_config = approach_resolved.pop("discovery", {"mode": "configured"})
        if not isinstance(discovery_config, dict):
            raise ConfigurationError(f"{context}.optional.discovery must be a mapping")
        template = approach.get("template", {})
        if not isinstance(template, dict):
            raise ConfigurationError(f"{context}.template must be a mapping")
        template_resolved = _resolve_component(template, f"{context}.template")
        template_enabled = template_resolved.pop("enabled")
        template_workflow = deep_merge(base, template_resolved)
        template_workflow["enabled"] = bool(approach_enabled and template_enabled)
        template_source = template_workflow.get("source", {})
        if not isinstance(template_source, dict):
            raise ConfigurationError(f"{context}.template.mandatory.source must be a mapping")
        template_source.update({"type": "experiment", "experiment_name": "__discovered__"})
        template_workflow["source"] = template_source
        discovery = {
            "enabled": bool(approach_enabled and discovery_config.get("mode", "configured") != "configured"),
            "config": discovery_config,
            "template": template_workflow,
        }
    return workflows, discovery


def _normalize_public_config(parsed: dict[str, Any]) -> dict[str, Any]:
    """Normalize the public ``model_registry`` component hierarchy."""

    if "required" in parsed or "optional" in parsed:
        raise ConfigurationError(
            "top-level required/optional blocks are no longer supported; use "
            "model_registry.mandatory and model_registry.optional"
        )
    component = parsed.get("model_registry")
    resolved = _resolve_component(component, "model_registry")
    if "project_id" in resolved:
        component_enabled = resolved.pop("enabled")
        defaults = deepcopy(_SIMPLE_REGISTRY_DEFAULTS)
        execution = {
            "selected_workflows": None,
            "continue_on_workflow_failure": not resolved.pop("stop_on_error", True),
            "safeguards": {
                "max_experiments": resolved.pop("max_experiments", 10000),
                "max_runs_per_experiment": resolved.pop("max_runs_per_experiment", 1000),
                "max_total_registrations": resolved.pop("max_total_registrations", 100000),
                "batch_size": resolved.pop("batch_size", 100),
            },
            "retry": {
                "max_attempts": resolved.pop("retry_attempts", 5),
                "initial_delay_seconds": 1,
                "multiplier": 2,
                "max_delay_seconds": 30,
            },
        }
        normalized: dict[str, Any] = {
            "enabled": component_enabled,
            "vertex_ai": {
                "project_id": resolved.pop("project_id"),
                "location": resolved.pop("location", "us-central1"),
                "staging_bucket": resolved.pop("staging_bucket"),
            },
            "registry": {
                "artifact_root_uri": resolved.pop("artifact_location", "./registry-artifacts")
            },
            "application_logging": {
                "level": resolved.pop("log_level", "INFO"),
                "format": "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                "date_format": "%Y-%m-%d %H:%M:%S",
            },
            "execution": execution,
            "registry_defaults": defaults,
            "management": {"list_models": {"enabled": False}, "inspect_models": []},
        }
        approaches = component.get("approaches", {})
        experiment_workflows, discovery = _simple_experiment_approach(
            approaches.get("model_from_experiments", {"enabled": False}), defaults
        )
        external_workflows = _simple_external_approach(
            approaches.get("model_from_external", {"enabled": False}), defaults
        )
        normalized["registry_models"] = {**experiment_workflows, **external_workflows}
        normalized["experiment_discovery"] = discovery
        return normalized
    component_enabled = resolved.get("enabled", True)
    defaults = resolved.pop("registry_defaults", {})
    if not isinstance(defaults, dict):
        raise ConfigurationError("model_registry.optional.registry_defaults must be a mapping")
    approaches = component.get("approaches", {})
    if not isinstance(approaches, dict):
        raise ConfigurationError("model_registry.approaches must be a mapping")
    experiment_workflows, discovery = _normalize_approach(
        approaches.get("model_from_experiments", {"enabled": False}),
        "model_registry.approaches.model_from_experiments",
        defaults,
        "experiment",
    )
    external_workflows, _ = _normalize_approach(
        approaches.get("model_from_external", {"enabled": False}),
        "model_registry.approaches.model_from_external",
        defaults,
        "external",
    )
    resolved["enabled"] = component_enabled
    resolved["registry_defaults"] = defaults
    resolved["registry_models"] = {**experiment_workflows, **external_workflows}
    resolved["experiment_discovery"] = discovery
    return resolved


def load_config(path: str | Path, environment: dict[str, str] | None = None) -> dict[str, Any]:
    """Load Model Registry YAML, normalize components, and resolve defaults.

    Args:
        path: YAML configuration path.
        environment: Optional replacement mapping instead of process environment.

    Returns:
        Fully normalized configuration dictionary.

    Raises:
        ConfigurationError: If the file is missing, malformed, or has bad sections.
    """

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
    return _apply_registry_defaults(substitute_environment(normalized, environment))
