"""Training result normalization shared by every adapter and framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mlops.experiments.utils.values import sanitize_metrics, sanitize_params


@dataclass(frozen=True)
class TrainingResult:
    """Normalized result produced by one adapter training invocation.

    Attributes mirror the public dictionary contract documented in the README.
    Only ``params`` and ``metrics`` are required from adapters.
    """

    params: dict[str, str | int | float | bool]
    metrics: dict[str, float]
    model: Any | None = None
    framework: str | None = None
    framework_version: str | None = None
    input_example: Any | None = None
    classification_metrics: dict[str, Any] | None = None
    time_series_metrics: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalize_time_series(points: Any) -> list[dict[str, Any]]:
    """Validate time-series points and normalize their metric mappings."""

    if points is None:
        return []
    if not isinstance(points, list):
        raise ValueError("time_series_metrics must be a list")
    normalized: list[dict[str, Any]] = []
    for index, point in enumerate(points):
        if not isinstance(point, dict) or "step" not in point or "metrics" not in point:
            raise ValueError(f"time_series_metrics[{index}] requires step and metrics")
        normalized.append({"step": point["step"], "metrics": sanitize_metrics(point["metrics"])})
    return normalized


def normalize_training_result(raw_result: dict[str, Any]) -> TrainingResult:
    """Validate and convert an adapter dictionary into ``TrainingResult``.

    Args:
        raw_result: Dictionary returned by an adapter's ``train_run`` function.

    Returns:
        A sanitized, immutable result safe for generic logging code.

    Raises:
        ValueError: If required fields or optional payload shapes are invalid.
    """

    if not isinstance(raw_result, dict):
        raise ValueError("train_run must return a dictionary")
    if "params" not in raw_result or "metrics" not in raw_result:
        raise ValueError("training result requires 'params' and 'metrics'")
    if not isinstance(raw_result["params"], dict) or not isinstance(raw_result["metrics"], dict):
        raise ValueError("training result params and metrics must be dictionaries")
    classification = raw_result.get("classification_metrics")
    if classification is not None and not isinstance(classification, dict):
        raise ValueError("classification_metrics must be a dictionary or null")
    artifacts = raw_result.get("artifacts") or []
    if not isinstance(artifacts, list) or any(not isinstance(item, dict) for item in artifacts):
        raise ValueError("artifacts must be a list of dictionaries")
    metadata = raw_result.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be a dictionary or null")
    return TrainingResult(
        model=raw_result.get("model"),
        params=sanitize_params(raw_result["params"]),
        metrics=sanitize_metrics(raw_result["metrics"]),
        framework=raw_result.get("framework"),
        framework_version=raw_result.get("framework_version"),
        input_example=raw_result.get("input_example"),
        classification_metrics=classification,
        time_series_metrics=_normalize_time_series(raw_result.get("time_series_metrics")),
        artifacts=artifacts,
        metadata=metadata,
    )

