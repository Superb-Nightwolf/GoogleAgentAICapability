"""Tests for native, artifact, and safe automatic fallback strategies."""

from pathlib import Path

import pytest

from mlops.experiments.config.config import ExperimentRuntime
from mlops.experiments.utils.model_logging import log_model
from mlops.experiments.utils.types import normalize_training_result
from mlops.experiments.utils.vertex_experiment import VertexRunSession


def runtime(strategy: str, tmp_path: Path) -> ExperimentRuntime:
    config = {
        "adapter": "test_adapter",
        "model_artifact_id": "validation-model",
        "logging": {"model": {"enabled": True, "strategy": strategy, "serializer": "pickle", "fallback_to_artifact": True}},
        "artifacts": {"root_uri": str(tmp_path)},
    }
    return ExperimentRuntime("key", "experiment", "run", "test", "test_adapter", "custom", 1, None, {}, config, str(tmp_path))


def test_native_model_logging(fake_backend, tmp_path) -> None:
    result = normalize_training_result({"model": {"x": 1}, "params": {}, "metrics": {}})
    metadata = log_model(fake_backend, VertexRunSession("experiment", "run"), runtime("native", tmp_path), result)
    assert metadata["mode"] == "native"
    assert metadata["artifact_id"].startswith("validation-model-")


def test_artifact_model_logging(fake_backend, tmp_path) -> None:
    result = normalize_training_result({"model": {"x": 1}, "params": {}, "metrics": {}})
    metadata = log_model(fake_backend, VertexRunSession("experiment", "run"), runtime("artifact", tmp_path), result)
    assert metadata["mode"] == "metadata_artifact"
    assert metadata["serializer"] == "pickle"
    assert Path(metadata["uri"]).is_file()


def test_auto_falls_back_only_for_compatibility_errors(fake_backend, tmp_path) -> None:
    result = normalize_training_result({"model": {"x": 1}, "params": {}, "metrics": {}})
    fake_backend.native_error = TypeError("unsupported model")
    metadata = log_model(fake_backend, VertexRunSession("experiment", "run"), runtime("auto", tmp_path), result)
    assert metadata["mode"] == "metadata_artifact"
    fake_backend.native_error = RuntimeError("network outage")
    with pytest.raises(RuntimeError, match="network outage"):
        log_model(fake_backend, VertexRunSession("experiment", "run"), runtime("auto", tmp_path), result)
