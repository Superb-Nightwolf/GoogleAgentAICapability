"""Training-output normalization using plain dictionaries."""

from __future__ import annotations

from typing import Any, Dict, Mapping

from mlops.experiments.utils.logger import get_logger

TrainingResult = Dict[str, Any]
_LOGGER = get_logger(__name__)


def normalize_training_result(value: Any) -> TrainingResult:
    """Validate and normalize a configured training function's output.

    Args:
        value: Mapping returned by the project training function.

    Returns:
        A dictionary containing all supported training-output keys with stable
        defaults for optional fields.

    Raises:
        TypeError: If the training function does not return a mapping.
        ValueError: If the required ``model`` key is missing.
    """
    if not isinstance(value, Mapping):
        raise TypeError(
            "The configured training function must return a mapping "
            "with at least a 'model' key."
        )
    if "model" not in value:
        raise ValueError("Training output is missing the required 'model' key.")

    normalized = {
        "model": value["model"],
        "params": dict(value.get("params", {}) or {}),
        "metrics": dict(value.get("metrics", {}) or {}),
        "classification_metrics": value.get("classification_metrics"),
        "time_series_metrics": list(
            value.get("time_series_metrics", []) or []
        ),
        "input_example": value.get("input_example"),
        "framework": value.get("framework"),
        "framework_version": value.get("framework_version"),
    }
    _LOGGER.debug(
        "event=training_result_normalized params=%d metrics=%d "
        "classification=%s time_series_points=%d framework=%s",
        len(normalized["params"]),
        len(normalized["metrics"]),
        normalized["classification_metrics"] is not None,
        len(normalized["time_series_metrics"]),
        normalized["framework"],
    )
    return normalized
