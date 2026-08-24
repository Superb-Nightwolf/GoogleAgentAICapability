"""Declarative adapter-catalog loading and reference resolution.

This module is project integration infrastructure, not model-specific code. A new
data-science package is connected by editing the adapter catalog and experiment
YAML only; neither the generic adapter nor ``mlops.experiments`` must change.
"""

from __future__ import annotations

import importlib
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

import yaml

from mlops.experiments.utils.config_loader import substitute_environment

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_MISSING = object()
_NOT_FOUND = object()

_SIMPLE_ADAPTER_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "safeguards": {"max_runs_per_experiment": 10000},
    "preparation": {
        "strategy": "single",
        "iterations_mode": "strict",
        "repeat_each": 1,
        "allow_empty": False,
    },
    "training": {
        "positional_arguments": [],
        "arguments": {
            "candidate": "$prepared.candidate",
            "model_config": "$prepared.model_config",
            "write_outputs": "$write_outputs",
        },
    },
    "result_mapping": {
        "model": {"source": "estimator", "default": None},
        "params": {"source": "training_parameters", "required": True},
        "metrics": {"source": "evaluation_metrics", "required": True},
        "framework": {"source": "framework_name", "default": None},
        "framework_version": {"source": "framework_version", "default": None},
        "input_example": {"source": "input_sample", "default": None},
        "classification_metrics": {"source": "classification_evaluation", "default": None},
        "time_series_metrics": {"source": "training_history", "default": []},
        "artifacts": {"source": "artifacts", "default": []},
        "metadata": {"source": "training_metadata", "default": {}},
    },
    "logging": {
        "include_candidate_params": True,
        "candidate_param_prefix": "candidate.",
        "static_params": {},
    },
}


class AdapterCatalogError(ValueError):
    """Raised when the adapter catalog or an integration definition is invalid."""


class AdapterReferenceError(AdapterCatalogError):
    """Raised when a declarative dotted reference cannot be resolved."""


class AdapterInvocationError(RuntimeError):
    """Raised when a configured data-science callable cannot be invoked."""


class AdapterResultMappingError(ValueError):
    """Raised when model-native output cannot satisfy TrainingResult mapping."""


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge adapter mappings without mutating either input.

    Args:
        base: Default catalog or integration values.
        override: Integration or experiment-local values that take precedence.

    Returns:
        A new recursively merged dictionary.
    """

    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def repository_path(value: str | Path) -> Path:
    """Resolve an absolute path or a repository-relative configuration path."""

    path = Path(value)
    return path if path.is_absolute() else _REPOSITORY_ROOT / path


def load_yaml_mapping(path_value: str | Path, *, description: str) -> dict[str, Any]:
    """Load one YAML mapping with contextual errors.

    Args:
        path_value: Absolute or repository-relative YAML path.
        description: User-facing description used in error messages.

    Returns:
        Parsed YAML root mapping.
    """

    path = repository_path(path_value)
    if not path.is_file():
        raise AdapterCatalogError(f"{description} does not exist: {path}")
    try:
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise AdapterCatalogError(f"invalid YAML in {description} {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise AdapterCatalogError(f"{description} must contain a root mapping: {path}")
    return substitute_environment(parsed)


def _resolve_component(value: Any, context: str) -> dict[str, Any]:
    """Resolve one component-first mandatory/optional mapping."""

    if not isinstance(value, dict):
        raise AdapterCatalogError(f"{context} must be a mapping")
    enabled = value.get("enabled", True)
    mandatory = value.get("mandatory", {})
    optional = value.get("optional", {})
    if not isinstance(enabled, bool):
        raise AdapterCatalogError(f"{context}.enabled must be boolean")
    if not isinstance(mandatory, dict) or not isinstance(optional, dict):
        raise AdapterCatalogError(f"{context}.mandatory and {context}.optional must be mappings")
    resolved = deep_merge(optional, mandatory)
    resolved["enabled"] = enabled
    return resolved


def normalize_adapter_catalog(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize the public ``experiment_adapters`` catalog hierarchy."""

    component = raw.get("experiment_adapters")
    resolved = _resolve_component(component, "experiment_adapters")
    if "max_runs_per_experiment" in resolved:
        simple_defaults = deepcopy(_SIMPLE_ADAPTER_DEFAULTS)
        simple_defaults["safeguards"]["max_runs_per_experiment"] = resolved.pop(
            "max_runs_per_experiment"
        )
        resolved["defaults"] = simple_defaults
    integrations = component.get("integrations", {})
    if not isinstance(integrations, dict):
        raise AdapterCatalogError("experiment_adapters.integrations must be a mapping")
    normalized: dict[str, Any] = {}
    for key, value in integrations.items():
        integration = _resolve_component(value, f"experiment_adapters.integrations.{key}")
        if "training_function" in integration:
            strategy = integration.pop("candidate_strategy", "single")
            candidate_values = integration.pop("candidate_values", {})
            preparation: dict[str, Any] = {
                "strategy": strategy,
                "iterations_mode": integration.pop("run_count_rule", "strict"),
                "repeat_each": integration.pop("repeat_each", 1),
                "allow_empty": integration.pop("allow_no_candidates", False),
            }
            if strategy == "grid":
                preparation["parameters"] = {
                    name: ({"source": path} if isinstance(path, str) else path)
                    for name, path in candidate_values.items()
                }
            elif strategy == "records":
                preparation["records"] = integration.pop("candidate_records", candidate_values)
            elif strategy == "single" and candidate_values:
                preparation["candidate"] = candidate_values
            output_fields = integration.pop("output_fields", {})
            mapping = deepcopy(_SIMPLE_ADAPTER_DEFAULTS["result_mapping"])
            aliases = {
                "model": "model",
                "parameters": "params",
                "metrics": "metrics",
                "framework": "framework",
                "framework_version": "framework_version",
                "input_example": "input_example",
                "classification_metrics": "classification_metrics",
                "time_series_metrics": "time_series_metrics",
                "artifacts": "artifacts",
                "metadata": "metadata",
            }
            for friendly_name, source in output_fields.items():
                target = aliases.get(friendly_name, friendly_name)
                if target not in mapping:
                    raise AdapterCatalogError(f"unknown output_fields key '{friendly_name}'")
                mapping[target]["source"] = source
            integration = {
                "enabled": integration.pop("enabled"),
                "model_config_path": integration.pop("model_config"),
                "framework": integration.pop("framework"),
                "flavor": integration.pop("model_flavor", "model"),
                "model_family": integration.pop("model_family", "model"),
                "preparation": preparation,
                "prepared_fields": {"flavor": "$integration.flavor"},
                "training": {"callable": integration.pop("training_function")},
                "result_mapping": mapping,
                **integration,
            }
        normalized[key] = integration
    resolved["integrations"] = normalized
    return resolved


def normalize_model_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize one public ``data_science_model`` configuration hierarchy."""

    resolved = _resolve_component(raw.get("data_science_model"), "data_science_model")
    if not resolved.get("enabled", True):
        raise AdapterCatalogError("data_science_model is disabled")
    return resolved


def get_path(value: Any, dotted_path: str, *, default: Any = _MISSING) -> Any:
    """Read nested mapping keys, object attributes, or list indexes.

    Args:
        value: Root mapping, object, or sequence.
        dotted_path: Dot-separated path. An empty path returns the root.
        default: Optional value returned when any path component is missing.

    Returns:
        Resolved value or the supplied default.

    Raises:
        AdapterReferenceError: If the path is invalid and no default is supplied.
    """

    if not dotted_path:
        return value
    current = value
    for component in dotted_path.split("."):
        try:
            if isinstance(current, dict):
                current = current[component]
            elif isinstance(current, (list, tuple)) and component.isdigit():
                current = current[int(component)]
            else:
                current = getattr(current, component)
        except (KeyError, IndexError, AttributeError, TypeError) as exc:
            if default is not _MISSING:
                return default
            raise AdapterReferenceError(f"reference path '{dotted_path}' is unavailable") from exc
    return current


def resolve_value(
    specification: Any,
    context: dict[str, Any],
    *,
    default_root: str | None = None,
) -> Any:
    """Resolve a literal, ``$root.path`` reference, or mapping specification.

    Mapping forms support ``value`` for a literal and ``source``/``default`` for
    a path. A source without an explicit ``root`` uses ``default_root``.
    """

    if isinstance(specification, str) and specification.startswith("$"):
        return get_path(context, specification[1:])
    if isinstance(specification, dict) and "$ref" in specification:
        return get_path(context, str(specification["$ref"]))
    if isinstance(specification, dict) and "value" in specification:
        return deepcopy(specification["value"])
    if isinstance(specification, dict) and "source" in specification:
        root_name = specification.get("root", default_root)
        root = context if root_name is None else context.get(str(root_name), _MISSING)
        if root is _MISSING:
            raise AdapterReferenceError(f"reference root '{root_name}' is unavailable")
        default = specification.get("default", _MISSING)
        return get_path(root, str(specification["source"]), default=default)
    return deepcopy(specification)


def resolve_template(value: Any, context: dict[str, Any]) -> Any:
    """Recursively resolve references embedded in lists and mapping templates."""

    if isinstance(value, dict):
        if "$ref" in value or "value" in value or "source" in value:
            return resolve_value(value, context)
        return {key: resolve_template(item, context) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_template(item, context) for item in value]
    return resolve_value(value, context)


def import_callable(import_path: str) -> Callable[..., Any]:
    """Import a callable expressed as ``package.module:function``.

    Args:
        import_path: Fully qualified module and attribute path.

    Returns:
        Imported callable.
    """

    if not isinstance(import_path, str) or import_path.count(":") != 1:
        raise AdapterCatalogError("callable must use 'package.module:function' syntax")
    module_name, attribute_name = import_path.split(":", 1)
    try:
        module = importlib.import_module(module_name)
        function = get_path(module, attribute_name)
    except (ImportError, ModuleNotFoundError, AttributeError, AdapterReferenceError) as exc:
        raise AdapterCatalogError(f"could not import configured callable '{import_path}': {exc}") from exc
    if not callable(function):
        raise AdapterCatalogError(f"configured object is not callable: {import_path}")
    return function


def invoke_configured(
    callable_path: str,
    arguments: dict[str, Any],
    context: dict[str, Any],
    positional_arguments: list[Any] | None = None,
) -> Any:
    """Resolve keyword arguments and invoke a catalog-defined callable.

    Args:
        callable_path: Import path in ``module:function`` form.
        arguments: Keyword-to-reference/literal mapping.
        context: Runtime roots available to argument references.
        positional_arguments: Optional ordered reference/literal specifications
            for existing positional-only data-science functions.

    Returns:
        Unmodified callable result.

    Raises:
        AdapterInvocationError: If argument resolution or execution fails.
    """

    if not isinstance(arguments, dict):
        raise AdapterCatalogError("configured callable arguments must be a mapping")
    if positional_arguments is not None and not isinstance(positional_arguments, list):
        raise AdapterCatalogError("configured positional_arguments must be a list")
    try:
        args = [
            resolve_template(value, context)
            for value in (positional_arguments or [])
        ]
        kwargs = {name: resolve_template(value, context) for name, value in arguments.items()}
        return import_callable(callable_path)(*args, **kwargs)
    except AdapterCatalogError:
        raise
    except Exception as exc:
        raise AdapterInvocationError(f"configured callable '{callable_path}' failed: {exc}") from exc


def load_integration(
    experiment_config: dict[str, Any],
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Resolve an integration and its independent model configuration.

    Args:
        experiment_config: Fully merged experiment definition containing
            ``adapter_config.catalog_path`` and ``integration_key``.

    Returns:
        Tuple of integration key, resolved integration mapping, and resolved
        data-science model configuration.
    """

    adapter_config = experiment_config.get("adapter_config", {})
    if not isinstance(adapter_config, dict):
        raise AdapterCatalogError("adapter_config must be a mapping")
    catalog_path = adapter_config.get("catalog_path", "src/experiment_adapters/config.yaml")
    integration_key = adapter_config.get("integration_key")
    if not isinstance(integration_key, str) or not integration_key.strip():
        raise AdapterCatalogError("adapter_config.integration_key must be configured")
    catalog = normalize_adapter_catalog(
        load_yaml_mapping(catalog_path, description="adapter catalog")
    )
    if not catalog.get("enabled", True):
        raise AdapterCatalogError("experiment_adapters component is disabled")
    version = catalog.get("version")
    if version != 1:
        raise AdapterCatalogError(f"unsupported adapter catalog version: {version!r}")
    integrations = catalog.get("integrations")
    if not isinstance(integrations, dict):
        raise AdapterCatalogError("adapter catalog integrations must be a mapping")
    raw_integration = integrations.get(integration_key)
    if not isinstance(raw_integration, dict):
        raise AdapterCatalogError(f"unknown adapter integration key '{integration_key}'")
    defaults = catalog.get("defaults", {})
    if not isinstance(defaults, dict):
        raise AdapterCatalogError("adapter catalog defaults must be a mapping")
    integration = deep_merge(defaults, raw_integration)
    overrides = adapter_config.get("integration_overrides", {})
    if not isinstance(overrides, dict):
        raise AdapterCatalogError("adapter_config.integration_overrides must be a mapping")
    integration = deep_merge(integration, overrides)
    if not integration.get("enabled", True):
        raise AdapterCatalogError(f"adapter integration '{integration_key}' is disabled")
    model_config_path = adapter_config.get("model_config_path", integration.get("model_config_path"))
    if not isinstance(model_config_path, str) or not model_config_path.strip():
        raise AdapterCatalogError(
            f"adapter integration '{integration_key}' requires model_config_path"
        )
    model_config = normalize_model_config(
        load_yaml_mapping(model_config_path, description="data-science model configuration")
    )
    model_overrides = adapter_config.get("model_overrides", {})
    if not isinstance(model_overrides, dict):
        raise AdapterCatalogError("adapter_config.model_overrides must be a mapping")
    model_config = deep_merge(model_config, model_overrides)
    model_config["config_path"] = str(repository_path(model_config_path))
    integration["catalog_path"] = str(repository_path(catalog_path))
    integration["model_config_path"] = str(repository_path(model_config_path))
    return integration_key, integration, model_config


def map_result_value(
    field_name: str,
    specification: Any,
    raw_result: Any,
) -> Any:
    """Map one model-native output field with required/default behavior.

    Args:
        field_name: Generic TrainingResult destination field.
        specification: Dotted source string or mapping with source/default/required.
        raw_result: Unmodified data-science callable result.

    Returns:
        Mapped field value.
    """

    if isinstance(specification, str):
        source, required, default = specification, False, None
    elif isinstance(specification, dict):
        if "value" in specification:
            return deepcopy(specification["value"])
        source = str(specification.get("source", ""))
        required = bool(specification.get("required", False))
        default = specification.get("default")
    else:
        raise AdapterResultMappingError(
            f"result_mapping.{field_name} must be a source string or mapping"
        )
    value = get_path(raw_result, source, default=_NOT_FOUND)
    if value is _NOT_FOUND:
        if required:
            raise AdapterResultMappingError(
                f"required result mapping '{field_name}' source '{source}' is missing"
            )
        return deepcopy(default)
    return value
