"""Integration tests for independent model code through compatibility adapters."""

from mlops.experiments.utils.adapter_loader import load_adapter
from mlops.experiments.utils.types import normalize_training_result


def _experiment_config(integration_key: str) -> dict:
    """Build minimal adapter configuration for one independent sample model."""

    return {
        "adapter_config": {
            "catalog_path": "src/experiment_adapters/config.yaml",
            "integration_key": integration_key,
            "model_overrides": {},
        },
    }


def test_sklearn_model_trains_through_adapter() -> None:
    adapter = load_adapter("generic_adapter")
    prepared = adapter.prepare_runs(
        environment="test",
        experiment_config=_experiment_config("sklearn_regression"),
    )[0]
    result = normalize_training_result(adapter.train_run(prepared, write_outputs=False))
    assert result.framework == "sklearn"
    assert result.model is not None
    assert result.metrics["validation_rmse"] > 0
    assert result.metadata["model_package"] == "src.data_science_models.sklearn_regression"


def test_lightgbm_model_trains_through_adapter() -> None:
    adapter = load_adapter("generic_adapter")
    prepared = adapter.prepare_runs(
        environment="test",
        experiment_config=_experiment_config("lightgbm_regression"),
    )[0]
    result = normalize_training_result(adapter.train_run(prepared, write_outputs=False))
    assert result.framework == "lightgbm"
    assert result.model is not None
    assert result.metrics["validation_rmse"] > 0
    assert result.metadata["model_package"] == "src.data_science_models.lightgbm_regression"


def test_data_science_packages_do_not_import_experiment_capability() -> None:
    from pathlib import Path

    sources = Path("src/data_science_models").rglob("*.py")
    assert all("mlops.experiments" not in path.read_text(encoding="utf-8") for path in sources)
