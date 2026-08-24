"""Fail-fast validation for resolved experiment configuration."""

from __future__ import annotations

from typing import Any

from mlops.experiments.config.config import ConfigurationError

_STRATEGIES = {"native", "artifact", "auto"}
_DIRECTIONS = {"minimize", "maximize"}
_SERIALIZERS = {"cloudpickle", "pickle", "joblib"}


def _required_text(mapping: dict[str, Any], key: str, context: str) -> None:
    """Require a non-empty string value in a mapping."""

    if not isinstance(mapping.get(key), str) or not mapping[key].strip():
        raise ConfigurationError(f"{context} requires non-empty '{key}'")


def validate_experiment(key: str, experiment: dict[str, Any]) -> None:
    """Validate one fully merged experiment definition."""

    context = f"experiment '{key}'"
    if not isinstance(experiment, dict):
        raise ConfigurationError(f"{context} must be a mapping")
    _required_text(experiment, "name", context)
    _required_text(experiment, "adapter", context)
    for flag in (
        "enabled",
        "create_if_missing",
        "reuse_if_exists",
        "run_reuse_if_exists",
        "append_timestamp",
    ):
        if flag in experiment and not isinstance(experiment[flag], bool):
            raise ConfigurationError(f"{context} {flag} must be boolean")
    for resource_key in ("tensorboard_resource", "run_tensorboard_resource"):
        resource = experiment.get(resource_key)
        if resource_key == "tensorboard_resource" and isinstance(resource, bool):
            continue
        if resource is not None and (not isinstance(resource, str) or not resource.strip()):
            expected = (
                "boolean, non-empty text, or null"
                if resource_key == "tensorboard_resource"
                else "non-empty text or null"
            )
            raise ConfigurationError(f"{context} {resource_key} must be {expected}")
    if "adapter_config" in experiment and not isinstance(experiment["adapter_config"], dict):
        raise ConfigurationError(f"{context} adapter_config must be a mapping")
    if "framework" in experiment and experiment["framework"] is not None:
        _required_text(experiment, "framework", context)
    iterations = experiment.get("iterations")
    if iterations is not None and (isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1):
        raise ConfigurationError(f"{context} iterations must be a positive integer")
    naming = experiment.get("run_naming", {})
    if not isinstance(naming, dict):
        raise ConfigurationError(f"{context} run_naming must be a mapping")
    components = naming.get("components", [])
    if components and (not isinstance(components, list) or any(not str(item).strip() for item in components)):
        raise ConfigurationError(f"{context} run_naming.components must contain names")
    max_length = naming.get("max_length", 128)
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
        raise ConfigurationError(f"{context} run_naming.max_length must be a positive integer")
    if "append_timestamp" in naming and not isinstance(naming["append_timestamp"], bool):
        raise ConfigurationError(f"{context} run_naming.append_timestamp must be boolean")
    logging_config = experiment.get("logging", {})
    if not isinstance(logging_config, dict):
        raise ConfigurationError(f"{context} logging must be a mapping")
    for flag in ("params", "metrics"):
        if flag in logging_config and not isinstance(logging_config[flag], bool):
            raise ConfigurationError(f"{context} logging.{flag} must be boolean")
    for block_name in ("autolog", "classification", "time_series", "model"):
        if block_name in logging_config and not isinstance(logging_config[block_name], dict):
            raise ConfigurationError(f"{context} logging.{block_name} must be a mapping")
    model = logging_config.get("model", {})
    strategy = model.get("strategy", "auto")
    if strategy not in _STRATEGIES:
        raise ConfigurationError(f"{context} has invalid model logging strategy '{strategy}'")
    serializer = model.get("serializer", "cloudpickle")
    if serializer not in _SERIALIZERS:
        raise ConfigurationError(f"{context} has invalid serializer '{serializer}'")
    artifacts = experiment.get("artifacts", {})
    if not isinstance(artifacts, dict):
        raise ConfigurationError(f"{context} artifacts must be a mapping")
    if model.get("enabled", True) and strategy == "artifact" and not artifacts.get("root_uri"):
        raise ConfigurationError(f"{context} requires artifacts.root_uri for artifact model logging")
    selection = experiment.get("selection", {})
    if not isinstance(selection, dict):
        raise ConfigurationError(f"{context} selection must be a mapping")
    direction = experiment.get("selection_direction", selection.get("direction"))
    if direction is not None and direction not in _DIRECTIONS:
        raise ConfigurationError(f"{context} has invalid selection direction '{direction}'")
    if selection.get("enabled"):
        metric = experiment.get("selection_metric", selection.get("metric"))
        if not metric:
            raise ConfigurationError(
                f"{context} has selection.enabled=true but selection_metric is not configured"
            )
        if direction not in _DIRECTIONS:
            raise ConfigurationError(f"{context} requires selection_direction minimize or maximize")
        top_n = selection.get("top_n", 5)
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            raise ConfigurationError(f"{context} selection.top_n must be a positive integer")
        attempts = selection.get("refresh_attempts", 1)
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
            raise ConfigurationError(f"{context} selection.refresh_attempts must be a positive integer")
        delay = selection.get("refresh_delay_seconds", 0)
        if isinstance(delay, bool) or not isinstance(delay, (int, float)) or delay < 0:
            raise ConfigurationError(f"{context} selection.refresh_delay_seconds cannot be negative")
    tracking_params = experiment.get("tracking_params", {})
    if not isinstance(tracking_params, dict):
        raise ConfigurationError(f"{context} tracking_params must be a mapping")
    if "strict_framework" in experiment and not isinstance(experiment["strict_framework"], bool):
        raise ConfigurationError(f"{context} strict_framework must be boolean")
    if "continue_on_run_failure" in experiment and not isinstance(
        experiment["continue_on_run_failure"], bool
    ):
        raise ConfigurationError(f"{context} continue_on_run_failure must be boolean")
    if artifacts.get("root_uri") is None and model.get("enabled", True) and strategy == "auto":
        if model.get("fallback_to_artifact", True):
            raise ConfigurationError(
                f"{context} uses auto model logging with artifact fallback but artifacts.root_uri is missing"
            )


def validate_config(config: dict[str, Any]) -> None:
    """Validate shared Vertex configuration and all experiment definitions."""

    if not isinstance(config, dict):
        raise ConfigurationError("configuration must be a mapping")
    if not isinstance(config.get("enabled", True), bool):
        raise ConfigurationError("experiments.enabled must be boolean")
    vertex = config.get("vertex_ai")
    if not isinstance(vertex, dict):
        raise ConfigurationError("vertex_ai must be configured")
    _required_text(vertex, "project_id", "vertex_ai")
    _required_text(vertex, "location", "vertex_ai")
    if vertex.get("staging_bucket") is not None:
        _required_text(vertex, "staging_bucket", "vertex_ai")
    execution = config.get("execution", {})
    if not isinstance(execution, dict):
        raise ConfigurationError("execution must be a mapping")
    for flag in (
        "continue_on_experiment_failure",
        "continue_on_run_failure",
        "write_production_outputs",
    ):
        if flag in execution and not isinstance(execution[flag], bool):
            raise ConfigurationError(f"execution.{flag} must be boolean")
    for limit_name, default in (("max_experiments", 1000), ("max_total_runs", 100000)):
        limit = execution.get(limit_name, default)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ConfigurationError(f"execution.{limit_name} must be a positive integer")
    experiments = config.get("experiments")
    if not isinstance(experiments, dict) or not experiments:
        raise ConfigurationError("at least one experiment must be configured")
    for key, experiment in experiments.items():
        if not isinstance(key, str) or not key.strip():
            raise ConfigurationError("experiment keys must be non-empty strings")
        validate_experiment(key, experiment)


def select_experiment_keys(config: dict[str, Any], only: list[str] | None) -> list[str]:
    """Return selected enabled keys and reject unknown requested keys."""

    experiments = config["experiments"]
    if only:
        unknown = [key for key in only if key not in experiments]
        if unknown:
            raise ConfigurationError(f"unknown experiment key(s): {', '.join(unknown)}")
        return [key for key in only if experiments[key].get("enabled", True)]
    return [key for key, value in experiments.items() if value.get("enabled", True)]
