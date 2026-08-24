"""ExperimentRun lifecycle and required logging behavior."""

from __future__ import annotations

import logging
from typing import Any

from mlops.experiments.config.config import ExperimentRuntime
from mlops.experiments.utils.logger import event
from mlops.experiments.utils.types import TrainingResult
from mlops.experiments.utils.values import sanitize_params
from mlops.experiments.utils.vertex_experiment import ExperimentBackend, VertexRunSession

LOGGER = logging.getLogger(__name__)


def platform_params(runtime: ExperimentRuntime, effective_framework: str | None) -> dict[str, Any]:
    """Build common capability parameters recorded for every run."""

    values = {
        "experiment.key": runtime.experiment_key,
        "experiment.name": runtime.experiment_name,
        "experiment.run_name": runtime.run_name,
        "experiment.model_family": runtime.experiment_config.get("model_family"),
        "experiment.framework": effective_framework,
        "experiment.environment": runtime.environment,
        "experiment.iteration": runtime.iteration,
        "experiment.run_id": runtime.run_id,
        "experiment.flavor": runtime.experiment_config.get("flavor"),
    }
    tracking_params = runtime.experiment_config.get("tracking_params", {})
    return sanitize_params(
        {
            **tracking_params,
            **{key: value for key, value in values.items() if value is not None},
        }
    )


def start_tracking_run(backend: ExperimentBackend, runtime: ExperimentRuntime) -> VertexRunSession:
    """Start a tracking run using configured reuse behavior."""

    session = backend.start_run(
        runtime.experiment_name,
        runtime.run_name,
        resume=bool(runtime.experiment_config.get("run_reuse_if_exists", False)),
        tensorboard=runtime.experiment_config.get("run_tensorboard_resource"),
    )
    event(LOGGER, "experiment_run_started", experiment_key=runtime.experiment_key, run_name=runtime.run_name)
    return session


def log_result_values(
    backend: ExperimentBackend,
    session: VertexRunSession,
    runtime: ExperimentRuntime,
    result: TrainingResult,
    *,
    effective_framework: str | None,
) -> None:
    """Log configured params, metrics, classification, and time-series payloads."""

    logging_config = runtime.experiment_config.get("logging", {})
    if logging_config.get("params", True):
        backend.log_params(session, {**result.params, **platform_params(runtime, effective_framework)})
        event(LOGGER, "parameters_logged", run_name=runtime.run_name)
    if logging_config.get("metrics", True):
        backend.log_metrics(session, result.metrics)
        event(LOGGER, "metrics_logged", run_name=runtime.run_name)
    classification = logging_config.get("classification", {})
    if classification.get("enabled", False) and result.classification_metrics:
        payload = {**result.classification_metrics}
        payload.setdefault("display_name", classification.get("display_name", "classification-metrics"))
        if "labels" not in payload or "matrix" not in payload:
            raise ValueError("classification metrics require labels and matrix")
        backend.log_classification_metrics(session, payload)
    time_series = logging_config.get("time_series", {})
    if time_series.get("enabled", False):
        for point in result.time_series_metrics:
            backend.log_time_series_metrics(session, point["metrics"], point["step"])


def end_tracking_run(backend: ExperimentBackend, session: VertexRunSession, state: str) -> None:
    """End a tracking run with a terminal state."""

    backend.end_run(session, state)
    event(LOGGER, "experiment_run_ended", run_name=session.run_name, state=state)
