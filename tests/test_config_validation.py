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
    for experiment in config["experiments"].values():
        adapter = load_adapter(experiment["adapter"])
        adapter.validate_adapter_config(experiment)
