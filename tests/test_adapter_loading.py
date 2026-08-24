"""Tests for short-name adapter loading and missing adapters."""

import pytest

from mlops.experiments.config.config import AdapterError
from mlops.experiments.utils.adapter_loader import load_adapter


def test_short_adapter_name_loads() -> None:
    adapter = load_adapter("generic_adapter")
    assert callable(adapter.prepare_runs)
    assert callable(adapter.train_run)


def test_missing_adapter_has_actionable_error() -> None:
    with pytest.raises(AdapterError, match="could not load adapter"):
        load_adapter("definitely_missing_adapter")


def test_adapter_loads_model_owned_config_and_overrides() -> None:
    adapter = load_adapter("generic_adapter")
    prepared = adapter.prepare_runs(
        environment="test",
        run_id="suite-1",
        experiment_config={
            "iterations": 1,
            "adapter_config": {
                "catalog_path": "src/experiment_adapters/config.yaml",
                "integration_key": "sklearn_regression",
                "model_overrides": {"training": {"alpha_candidates": [2.5]}},
            },
        },
    )
    assert prepared[0]["candidate"]["alpha"] == 2.5
    assert prepared[0]["run_id"] == "suite-1"
    assert prepared[0]["flavor"] == "sklearn-estimator"
