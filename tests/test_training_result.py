"""Tests for TrainingResult validation and sanitization."""

import pytest

from mlops.experiments.utils.types import normalize_training_result


def test_minimal_result_normalizes() -> None:
    result = normalize_training_result({"params": {"depth": 3}, "metrics": {"score": 0.8}})
    assert result.params == {"depth": 3}
    assert result.metrics == {"score": 0.8}
    assert result.model is None


def test_missing_fields_fail() -> None:
    with pytest.raises(ValueError, match="requires 'params' and 'metrics'"):
        normalize_training_result({"metrics": {}})


def test_non_finite_metric_fails() -> None:
    with pytest.raises(ValueError, match="finite"):
        normalize_training_result({"params": {}, "metrics": {"loss": float("nan")}})

