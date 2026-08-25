"""Tests for actionable fail-fast configuration errors."""

import pytest

from mlops.experiments.config.config import ConfigurationError
from mlops.experiments.config.config import DEFAULT_CONFIG_PATH
from mlops.experiments.utils.adapter_loader import load_adapter
from mlops.experiments.utils.config_loader import load_config
from mlops.experiments.utils.config_validator import select_experiment_keys, validate_config


def test_valid_config_passes(valid_config) -> None:
    validate_config(valid_config)


def test_selection_requires_metric(valid_config) -> None:
    experiment = valid_config["experiments"]["model_a"]
    experiment["selection"] = {"enabled": True}
    with pytest.raises(ConfigurationError, match="selection_metric"):
        validate_config(valid_config)


def test_invalid_strategy_is_rejected(valid_config) -> None:
    valid_config["experiments"]["model_a"]["logging"]["model"]["strategy"] = "mystery"
    with pytest.raises(ConfigurationError, match="invalid model logging strategy"):
        validate_config(valid_config)


def test_unknown_experiment_key_is_rejected(valid_config) -> None:
    with pytest.raises(ConfigurationError, match="unknown experiment"):
        select_experiment_keys(valid_config, ["not_configured"])


def test_shipped_experiment_and_adapter_catalog_preflight() -> None:
    config = load_config(DEFAULT_CONFIG_PATH, {})
    validate_config(config)
    assert config["vertex_ai"]["project_id"] == "p-636-np-udp-adt-ds-operations"
    assert config["vertex_ai"]["location"] == "us-central1"
    assert config["vertex_ai"]["staging_bucket"] == (
        "gs://gcp-gcs-636-np-udp-adt-ds-operations-staging-bucket"
    )
    assert config["artifacts"]["root_uri"] == (
        "gs://gcp-gcs-636-np-udp-adt-ds-operations-staging-bucket/mlops/experiments"
    )
    for experiment in config["experiments"].values():
        adapter = load_adapter(experiment["adapter"])
        adapter.validate_adapter_config(experiment)


def test_shipped_experiment_cloud_defaults_allow_environment_overrides() -> None:
    config = load_config(
        DEFAULT_CONFIG_PATH,
        {
            "VERTEX_PROJECT_ID": "override-project",
            "VERTEX_STAGING_BUCKET": "gs://override-bucket",
            "EXPERIMENT_ARTIFACT_ROOT": "gs://override-bucket/experiments",
        },
    )
    assert config["vertex_ai"]["project_id"] == "override-project"
    assert config["vertex_ai"]["staging_bucket"] == "gs://override-bucket"
    assert config["artifacts"]["root_uri"] == "gs://override-bucket/experiments"
