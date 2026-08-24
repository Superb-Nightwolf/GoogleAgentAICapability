"""Tests for candidate-to-runtime construction and framework precedence."""

import pytest

from mlops.experiments.experiment_run import build_runtime, resolve_framework


def test_runtime_builder_maps_one_candidate() -> None:
    config = {
        "name": "My Experiment",
        "adapter": "test_adapter",
        "framework": "sklearn",
        "append_timestamp": False,
        "run_naming": {"components": ["iteration", "entity"], "append_timestamp": False},
        "artifacts": {"root_uri": "./artifacts"},
    }
    runtime = build_runtime(
        experiment_key="definition",
        experiment_config=config,
        prepared={"iteration": 1, "entity": "one"},
        environment="test",
        run_id="suite-1",
    )
    assert runtime.experiment_name == "my-experiment"
    assert runtime.run_name == "iter-01-one"
    assert runtime.prepared["entity"] == "one"


def test_framework_mismatch_adapter_wins_and_strict_can_fail() -> None:
    assert resolve_framework("sklearn", "xgboost") == "xgboost"
    with pytest.raises(ValueError, match="differs"):
        resolve_framework("sklearn", "xgboost", strict=True)
