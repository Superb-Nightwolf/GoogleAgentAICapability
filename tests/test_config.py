from pathlib import Path

import pytest

from mlops.experiments.config import load_config


ROOT = Path(__file__).resolve().parents[1]


def test_supported_config_loads(monkeypatch):
    monkeypatch.setenv("GCP_PROJECT_ID", "unit-test-project")
    monkeypatch.setenv("VERTEX_STAGING_BUCKET", "gs://unit-test-bucket")
    config = load_config(
        ROOT / "mlops/experiments/examples/configs/supported_sklearn.yaml"
    )
    assert config["experiment"]["name"] == "vertex-supported-flavor-test"
    assert config["logging"]["model"]["strategy"] == "native"
    assert config["selection"]["enabled"] is True
    assert config["selection"]["metric"] == "accuracy"
    assert config["logging"]["autolog"]["enabled"] is False
    assert config["logging"]["autolog"]["disable_after_training"] is True


def test_unsupported_config_uses_auto_fallback(monkeypatch):
    monkeypatch.setenv("GCP_PROJECT_ID", "unit-test-project")
    monkeypatch.setenv("VERTEX_STAGING_BUCKET", "gs://unit-test-bucket")
    config = load_config(
        ROOT / "mlops/experiments/examples/configs/unsupported_lightgbm.yaml"
    )
    assert config["logging"]["model"]["strategy"] == "auto"
    assert config["training"]["module"].endswith("unsupported_lightgbm")


def test_missing_project_environment_variable_fails(monkeypatch):
    monkeypatch.delenv("GCP_PROJECT_ID", raising=False)
    monkeypatch.setenv("VERTEX_STAGING_BUCKET", "gs://unit-test-bucket")
    with pytest.raises(ValueError, match="GCP_PROJECT_ID"):
        load_config(ROOT / "mlops/experiments/config.yaml")


def test_autolog_config_loads_with_tensorboard(monkeypatch):
    """The autolog example should expose enabled lifecycle configuration."""
    monkeypatch.setenv("GCP_PROJECT_ID", "unit-test-project")
    monkeypatch.setenv("VERTEX_STAGING_BUCKET", "gs://unit-test-bucket")
    monkeypatch.setenv(
        "VERTEX_TENSORBOARD_RESOURCE",
        "projects/p/locations/us-central1/tensorboards/123",
    )
    config = load_config(
        ROOT
        / "mlops/experiments/examples/configs/supported_sklearn_autolog.yaml"
    )
    assert config["logging"]["autolog"]["enabled"] is True
    assert config["logging"]["autolog"]["disable_after_training"] is True
    assert config["experiment"]["tensorboard_resource"].endswith(
        "/tensorboards/123"
    )
