"""Declarative generic-adapter strategies, mappings, safeguards, and errors."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from mlops.experiments.config.config import DEFAULT_CONFIG_PATH
from mlops.experiments.utils.config_loader import load_config
from src.experiment_adapters.config import (
    AdapterCatalogError,
    AdapterInvocationError,
    AdapterResultMappingError,
)
from src.experiment_adapters.generic_adapter import prepare_runs, train_run


def test_shipped_ds_friendly_config_prepares_and_trains() -> None:
    """Friendly shipped keys expand into a working generic adapter execution."""

    experiment = load_config(DEFAULT_CONFIG_PATH, {})["experiments"]["sklearn_model"]
    runs = prepare_runs(environment="test", experiment_config=experiment)
    result = train_run(runs[0], write_outputs=False)
    assert len(runs) == 2
    assert "validation_rmse" in result["metrics"]


def _write_yaml(path: Path, value: dict) -> Path:
    """Write test configuration and return its absolute path."""

    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    return path.resolve()


def _model_config(tmp_path: Path, **values) -> Path:
    """Create one test-owned data-science model configuration."""

    return _write_yaml(
        tmp_path / "model.yaml",
        {
            "data_science_model": {
                "enabled": True,
                "mandatory": {"base_quality": 100, **values},
                "optional": {},
            }
        },
    )


def _catalog(
    tmp_path: Path,
    model_path: Path,
    *,
    preparation: dict,
    max_runs: int = 100,
    callable_path: str = "tests.fixtures.generic_model:train_candidate",
    mapping: dict | None = None,
) -> Path:
    """Create a complete adapter catalog for one test integration."""

    result_mapping = mapping or {
        "model": {"source": "native_model", "default": None},
        "params": {"source": "native_params", "required": True},
        "metrics": {"source": "native_metrics", "required": True},
        "framework": {"source": "native_framework", "default": None},
        "metadata": {"source": "native_metadata", "default": {}},
    }
    return _write_yaml(
        tmp_path / "catalog.yaml",
        {
            "experiment_adapters": {
                "enabled": True,
                "mandatory": {"version": 1},
                "optional": {
                    "defaults": {
                        "enabled": True,
                        "safeguards": {"max_runs_per_experiment": max_runs},
                        "training": {
                            "arguments": {
                                "candidate": "$prepared.candidate",
                                "model_config": "$prepared.model_config",
                                "write_outputs": "$write_outputs",
                            }
                        },
                        "logging": {
                            "include_candidate_params": True,
                            "candidate_param_prefix": "candidate.",
                            "static_params": {},
                        },
                        "result_mapping": result_mapping,
                    }
                },
                "integrations": {
                    "model": {
                        "enabled": True,
                        "mandatory": {
                            "model_config_path": str(model_path),
                            "framework": "test-framework",
                            "training": {"callable": callable_path},
                        },
                        "optional": {
                            "flavor": "test-flavor",
                            "model_family": "regression",
                            "preparation": preparation,
                            "prepared_fields": {"flavor": "$integration.flavor"},
                        },
                    }
                },
            }
        },
    )


def _experiment(catalog_path: Path, *, iterations: int | None = None) -> dict:
    """Create experiment-side integration selection."""

    config = {
        "adapter_config": {
            "catalog_path": str(catalog_path),
            "integration_key": "model",
            "integration_overrides": {},
            "model_overrides": {},
        }
    }
    if iterations is not None:
        config["iterations"] = iterations
    return config


def test_single_strategy_can_repeat_to_requested_iterations(tmp_path) -> None:
    model = _model_config(tmp_path)
    catalog = _catalog(
        tmp_path,
        model,
        preparation={
            "strategy": "single",
            "candidate": {"depth": 4},
            "iterations_mode": "repeat",
        },
    )
    runs = prepare_runs(
        environment="test",
        experiment_config=_experiment(catalog, iterations=3),
    )
    assert len(runs) == 3
    assert [run["repetition"] for run in runs] == [1, 2, 3]


def test_grid_strategy_generates_cartesian_candidates_and_maps_result(tmp_path) -> None:
    model = _model_config(tmp_path, depths=[2, 4], rates=[0.1, 0.2, 0.3])
    catalog = _catalog(
        tmp_path,
        model,
        preparation={
            "strategy": "grid",
            "iterations_mode": "strict",
            "parameters": {
                "depth": {"source": "depths"},
                "rate": {"source": "rates"},
            },
        },
    )
    runs = prepare_runs(environment="test", experiment_config=_experiment(catalog, iterations=6))
    assert len(runs) == 6
    assert {(run["depth"], run["rate"]) for run in runs} == {
        (2, 0.1), (2, 0.2), (2, 0.3), (4, 0.1), (4, 0.2), (4, 0.3)
    }
    result = train_run(runs[0], write_outputs=False)
    assert result["framework"] == "test-framework"
    assert result["params"]["candidate.depth"] == 2
    assert result["params"]["model.flavor"] == "test-flavor"
    assert result["metadata"]["integration_key"] == "model"


def test_records_and_callable_preparation_strategies(tmp_path) -> None:
    model = _model_config(tmp_path, candidate_records=[{"segment": "a"}, {"segment": "b"}])
    records_catalog = _catalog(
        tmp_path,
        model,
        preparation={
            "strategy": "records",
            "records": {"source": "candidate_records"},
            "iterations_mode": "strict",
        },
    )
    records = prepare_runs(environment="test", experiment_config=_experiment(records_catalog))
    assert [run["segment"] for run in records] == ["a", "b"]

    callable_catalog = _catalog(
        tmp_path,
        model,
        preparation={
            "strategy": "callable",
            "callable": "tests.fixtures.generic_model:prepare_candidates",
            "arguments": {
                "model_config": "$model_config",
                "environment": "$environment",
            },
            "iterations_mode": "strict",
        },
    )
    callable_runs = prepare_runs(environment="qa", experiment_config=_experiment(callable_catalog))
    assert callable_runs[0]["environment_factor"] == "qa"


def test_unknown_integration_and_safeguard_fail_actionably(tmp_path) -> None:
    model = _model_config(tmp_path, values=[1, 2, 3])
    catalog = _catalog(
        tmp_path,
        model,
        max_runs=2,
        preparation={
            "strategy": "grid",
            "parameters": {"value": {"source": "values"}},
            "iterations_mode": "strict",
        },
    )
    with pytest.raises(AdapterCatalogError, match="exceeds max_runs_per_experiment"):
        prepare_runs(environment="test", experiment_config=_experiment(catalog))
    unknown = _experiment(catalog)
    unknown["adapter_config"]["integration_key"] = "missing"
    with pytest.raises(AdapterCatalogError, match="unknown adapter integration"):
        prepare_runs(environment="test", experiment_config=unknown)


def test_training_and_required_mapping_failures_keep_context(tmp_path) -> None:
    model = _model_config(tmp_path)
    failing_catalog = _catalog(
        tmp_path,
        model,
        preparation={"strategy": "single", "iterations_mode": "strict"},
        callable_path="tests.fixtures.generic_model:fail_training",
    )
    prepared = prepare_runs(environment="test", experiment_config=_experiment(failing_catalog))[0]
    with pytest.raises(AdapterInvocationError, match="intentional data-science failure"):
        train_run(prepared)

    bad_mapping = {
        "params": {"source": "missing_params", "required": True},
        "metrics": {"source": "native_metrics", "required": True},
    }
    mapping_catalog = _catalog(
        tmp_path,
        model,
        preparation={"strategy": "single", "iterations_mode": "strict"},
        mapping=bad_mapping,
    )
    prepared = prepare_runs(environment="test", experiment_config=_experiment(mapping_catalog))[0]
    with pytest.raises(AdapterResultMappingError, match="required result mapping 'params'"):
        train_run(prepared)
