"""Configuration loading and validation for Vertex AI Experiments."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml

from mlops.experiments.utils.logger import get_logger

CapabilityConfig = Dict[str, Any]

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_LOGGER = get_logger(__name__)


def _resolve_env(value: Any) -> Any:
    """Recursively resolve environment-variable expressions.

    Supported expressions are ``${NAME}`` and ``${NAME:-default}``.

    Args:
        value: Scalar, list, or mapping loaded from YAML.

    Returns:
        A value with all supported environment expressions resolved.

    Raises:
        ValueError: If a required environment variable has no value or default.
    """
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            """Resolve one regular-expression match from the environment."""
            name, default = match.group(1), match.group(2)
            resolved = os.getenv(name, default)
            if resolved is None:
                raise ValueError(
                    f"Required environment variable '{name}' is not set."
                )
            return resolved

        return _ENV_PATTERN.sub(replace, value)
    if isinstance(value, list):
        return [_resolve_env(item) for item in value]
    if isinstance(value, dict):
        return {key: _resolve_env(item) for key, item in value.items()}
    return value


def _section(data: Mapping[str, Any], name: str) -> Dict[str, Any]:
    """Read one required mapping section from the YAML document.

    Args:
        data: Parsed YAML root mapping.
        name: Required section name.

    Returns:
        A mutable dictionary containing the requested section.

    Raises:
        ValueError: If the section is missing or is not a mapping.
    """
    section = data.get(name)
    if not isinstance(section, Mapping):
        raise ValueError(f"Configuration section '{name}' is required.")
    return dict(section)


def load_config(config_path: str | Path) -> CapabilityConfig:
    """Load, normalize, and validate an experiment YAML configuration.

    Args:
        config_path: Path to the YAML file.

    Returns:
        A validated plain dictionary consumed by the capability functions.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If the YAML structure or a configuration value is invalid.
    """
    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Experiment config was not found: {path}")

    _LOGGER.debug("event=config_load_started path=%s", path)
    with path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}

    if not isinstance(raw, Mapping):
        raise ValueError("The YAML root must be a mapping.")

    data = _resolve_env(dict(raw))
    vertex_raw = _section(data, "vertex_ai")
    experiment_raw = _section(data, "experiment")
    run_raw = _section(data, "run")
    training_raw = _section(data, "training")
    logging_raw = _section(data, "logging")
    application_logging_raw = dict(data.get("application_logging", {}) or {})
    selection_raw = dict(data.get("selection", {}) or {})

    autolog_raw = dict(logging_raw.get("autolog", {}) or {})
    classification_raw = dict(logging_raw.get("classification", {}) or {})
    time_series_raw = dict(logging_raw.get("time_series", {}) or {})
    model_raw = dict(logging_raw.get("model", {}) or {})

    config: CapabilityConfig = {
        "application_logging": {
            "level": str(
                application_logging_raw.get(
                    "level", os.getenv("MLOPS_LOG_LEVEL", "INFO")
                )
            ).upper(),
            "format": str(
                application_logging_raw.get(
                    "format",
                    "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                )
            ),
            "date_format": str(
                application_logging_raw.get(
                    "date_format", "%Y-%m-%d %H:%M:%S"
                )
            ),
        },
        "vertex_ai": {
            "project_id": str(vertex_raw["project_id"]),
            "location": str(vertex_raw.get("location", "us-central1")),
            "staging_bucket": str(vertex_raw["staging_bucket"]).rstrip("/"),
            "metadata_store_id": str(
                vertex_raw.get("metadata_store_id", "default")
            ),
        },
        "experiment": {
            "name": str(experiment_raw["name"]),
            "description": experiment_raw.get("description"),
            "create_if_missing": bool(
                experiment_raw.get("create_if_missing", True)
            ),
            "reuse_if_exists": bool(
                experiment_raw.get("reuse_if_exists", True)
            ),
            "tensorboard_resource": experiment_raw.get(
                "tensorboard_resource"
            ),
        },
        "run": {
            "name": str(run_raw["name"]),
            "append_timestamp": bool(run_raw.get("append_timestamp", True)),
            "reuse_if_exists": bool(run_raw.get("reuse_if_exists", False)),
            "tensorboard_resource": run_raw.get("tensorboard_resource"),
        },
        "training": {
            "module": str(training_raw["module"]),
            "function": str(training_raw.get("function", "train")),
            "arguments": dict(training_raw.get("arguments", {}) or {}),
        },
        "logging": {
            "autolog": {
                "enabled": bool(autolog_raw.get("enabled", False)),
                "disable_after_training": bool(
                    autolog_raw.get("disable_after_training", True)
                ),
            },
            "params": bool(logging_raw.get("params", True)),
            "metrics": bool(logging_raw.get("metrics", True)),
            "classification": {
                "enabled": bool(classification_raw.get("enabled", True)),
                "display_name": str(
                    classification_raw.get(
                        "display_name", "classification-metrics"
                    )
                ),
            },
            "time_series": {
                "enabled": bool(time_series_raw.get("enabled", False)),
            },
            "model": {
                "enabled": bool(model_raw.get("enabled", True)),
                "strategy": str(model_raw.get("strategy", "auto")).lower(),
                "artifact_id": str(
                    model_raw.get("artifact_id", "trained-model")
                ),
                "display_name": str(
                    model_raw.get("display_name", "trained-model")
                ),
                "gcs_uri": model_raw.get("gcs_uri"),
                "serializer": str(
                    model_raw.get("serializer", "cloudpickle")
                ).lower(),
                "input_example_enabled": bool(
                    model_raw.get("input_example_enabled", True)
                ),
            },
        },
        "selection": {
            "enabled": bool(selection_raw.get("enabled", False)),
            "metric": str(selection_raw.get("metric", "accuracy")),
            "direction": str(
                selection_raw.get("direction", "maximize")
            ).lower(),
            "top_n": int(selection_raw.get("top_n", 5)),
            "include_time_series": bool(
                selection_raw.get("include_time_series", False)
            ),
            "completed_runs_only": bool(
                selection_raw.get("completed_runs_only", True)
            ),
            "mark_champion": bool(
                selection_raw.get("mark_champion", True)
            ),
            "stage_param_key": str(
                selection_raw.get("stage_param_key", "selection.stage")
            ),
            "champion_value": str(
                selection_raw.get("champion_value", "champion")
            ),
            "challenger_value": str(
                selection_raw.get("challenger_value", "challenger")
            ),
            "write_manifest": bool(
                selection_raw.get("write_manifest", True)
            ),
            "manifest_uri": selection_raw.get("manifest_uri"),
            "refresh_attempts": int(
                selection_raw.get("refresh_attempts", 3)
            ),
            "refresh_delay_seconds": float(
                selection_raw.get("refresh_delay_seconds", 2.0)
            ),
            "fail_on_error": bool(
                selection_raw.get("fail_on_error", False)
            ),
        },
    }
    validate_config(config)
    _LOGGER.debug(
        "event=config_load_completed experiment=%s run=%s training_module=%s",
        config["experiment"]["name"],
        config["run"]["name"],
        config["training"]["module"],
    )
    return config


def validate_config(config: CapabilityConfig) -> None:
    """Validate required values and cross-field dependencies.

    Args:
        config: Normalized capability configuration.

    Raises:
        ValueError: If a required field or cross-field dependency is invalid.
    """
    vertex_cfg = config["vertex_ai"]
    logging_cfg = config["logging"]
    model_cfg = logging_cfg["model"]
    selection_cfg = config["selection"]
    application_logging_cfg = config["application_logging"]

    if not vertex_cfg["project_id"]:
        raise ValueError("vertex_ai.project_id cannot be empty.")
    if not vertex_cfg["staging_bucket"].startswith("gs://"):
        raise ValueError("vertex_ai.staging_bucket must start with 'gs://'.")
    if model_cfg["strategy"] not in {"auto", "native", "artifact"}:
        raise ValueError(
            "logging.model.strategy must be one of: auto, native, artifact."
        )
    if model_cfg["serializer"] not in {"cloudpickle", "pickle", "joblib"}:
        raise ValueError(
            "logging.model.serializer must be one of: cloudpickle, pickle, "
            "joblib."
        )
    valid_levels = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"}
    if application_logging_cfg["level"] not in valid_levels:
        raise ValueError(
            "application_logging.level must be one of: "
            + ", ".join(sorted(valid_levels))
            + "."
        )
    if logging_cfg["autolog"]["enabled"]:
        experiment_tensorboard = config["experiment"].get(
            "tensorboard_resource"
        )
        if experiment_tensorboard is False:
            raise ValueError(
                "logging.autolog.enabled cannot be used when "
                "experiment.tensorboard_resource is false. Vertex AI "
                "autologging requires an experiment TensorBoard setting."
            )
    if logging_cfg["time_series"]["enabled"]:
        tensorboard = (
            config["run"].get("tensorboard_resource")
            or config["experiment"].get("tensorboard_resource")
        )
        if not tensorboard:
            raise ValueError(
                "Time-series logging requires experiment.tensorboard_resource "
                "or run.tensorboard_resource."
            )
    if selection_cfg["direction"] not in {"maximize", "minimize"}:
        raise ValueError(
            "selection.direction must be either 'maximize' or 'minimize'."
        )
    if selection_cfg["top_n"] < 1:
        raise ValueError("selection.top_n must be at least 1.")
    if not selection_cfg["metric"].strip():
        raise ValueError("selection.metric cannot be empty.")
    if not selection_cfg["stage_param_key"].strip():
        raise ValueError("selection.stage_param_key cannot be empty.")
    if selection_cfg["refresh_attempts"] < 1:
        raise ValueError("selection.refresh_attempts must be at least 1.")
    if selection_cfg["refresh_delay_seconds"] < 0:
        raise ValueError(
            "selection.refresh_delay_seconds cannot be negative."
        )
    manifest_uri = selection_cfg.get("manifest_uri")
    if manifest_uri and not str(manifest_uri).startswith("gs://"):
        raise ValueError("selection.manifest_uri must start with 'gs://'.")
    if selection_cfg["enabled"] and not (
        logging_cfg["metrics"] or logging_cfg["autolog"]["enabled"]
    ):
        raise ValueError(
            "selection.enabled requires logging.metrics or "
            "logging.autolog.enabled so the configured selection metric can "
            "be available."
        )
