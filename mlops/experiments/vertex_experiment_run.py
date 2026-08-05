"""Functions for Vertex AI ExperimentRun creation, logging, and state changes."""

from __future__ import annotations

from typing import Any, Dict

from mlops.experiments.config import CapabilityConfig
from mlops.experiments.types import TrainingResult
from mlops.experiments.utils.logger import get_logger
from mlops.experiments.utils.model_logging import log_model
from mlops.experiments.utils.naming import build_run_name
from mlops.experiments.utils.values import flatten_mapping

_LOGGER = get_logger(__name__)


def create_experiment_run(config: CapabilityConfig, experiment: Any) -> Any:
    """Create or retrieve one Vertex AI ExperimentRun.

    Args:
        config: Validated capability configuration.
        experiment: Parent ``aiplatform.Experiment`` object.

    Returns:
        A ``google.cloud.aiplatform.ExperimentRun`` SDK object.

    Raises:
        ValueError: If the generated run already exists and reuse is disabled.
        google.api_core.exceptions.GoogleAPICallError: If the Vertex API call
            fails.
    """
    from google.cloud import aiplatform

    run_cfg = config["run"]
    vertex_cfg = config["vertex_ai"]
    run_name = build_run_name(run_cfg["name"], run_cfg["append_timestamp"])

    _LOGGER.info(
        "event=experiment_run_lookup_started experiment=%s run=%s",
        getattr(experiment, "name", config["experiment"]["name"]),
        run_name,
    )
    existing = aiplatform.ExperimentRun.get(
        run_name=run_name,
        experiment=experiment,
        project=vertex_cfg["project_id"],
        location=vertex_cfg["location"],
    )
    if existing is not None:
        if run_cfg["reuse_if_exists"]:
            _LOGGER.info(
                "event=experiment_run_reused run=%s resource_name=%s",
                run_name,
                getattr(existing, "resource_name", "unknown"),
            )
            return existing
        raise ValueError(
            f"Experiment run '{run_name}' already exists and reuse is disabled."
        )

    _LOGGER.info("event=experiment_run_creation_started run=%s", run_name)
    run = aiplatform.ExperimentRun.create(
        run_name=run_name,
        experiment=experiment,
        tensorboard=run_cfg.get("tensorboard_resource"),
        project=vertex_cfg["project_id"],
        location=vertex_cfg["location"],
    )
    _LOGGER.info(
        "event=experiment_run_created run=%s resource_name=%s",
        run_name,
        getattr(run, "resource_name", "unknown"),
    )
    return run


def start_experiment_run(config: CapabilityConfig, run: Any) -> Any:
    """Attach an existing ExperimentRun to the current SDK session.

    The capability creates the run explicitly with
    ``ExperimentRun.create()`` and then calls the package-level
    ``aiplatform.start_run(..., resume=True)`` API. This makes the same run
    current for autologging and package-level experiment logging functions.

    Args:
        config: Validated capability configuration.
        run: Existing ``aiplatform.ExperimentRun`` SDK object.

    Returns:
        The current ``aiplatform.ExperimentRun`` returned by ``start_run``.

    Raises:
        google.api_core.exceptions.GoogleAPICallError: If the run cannot be
            attached to the current SDK session.
    """
    from google.cloud import aiplatform

    run_name = getattr(run, "name", config["run"]["name"])
    tensorboard = config["run"].get("tensorboard_resource")
    _LOGGER.info("event=experiment_run_start_started run=%s", run_name)
    current_run = aiplatform.start_run(
        run=run_name,
        tensorboard=tensorboard,
        resume=True,
    )
    _LOGGER.info(
        "event=experiment_run_started run=%s resource_name=%s",
        run_name,
        getattr(current_run, "resource_name", "unknown"),
    )
    return current_run


def _execution_state(state_name: str) -> Any:
    """Convert a configured state name to the Vertex Execution enum.

    Args:
        state_name: Enum member name such as ``COMPLETE`` or ``FAILED``.

    Returns:
        ``google.cloud.aiplatform_v1.types.Execution.State`` member.

    Raises:
        ValueError: If the requested state is not defined by the SDK enum.
    """
    from google.cloud.aiplatform_v1.types import Execution as GapicExecution

    normalized = str(state_name).strip().upper()
    try:
        return getattr(GapicExecution.State, normalized)
    except AttributeError as exc:
        raise ValueError(f"Unsupported experiment run state: {state_name}") from exc


def end_experiment_run(run: Any, state: str = "COMPLETE") -> None:
    """End the current ExperimentRun with a terminal execution state.

    Args:
        run: Target ``aiplatform.ExperimentRun`` object.
        state: Terminal state name. Common values are ``COMPLETE`` and
            ``FAILED``.

    Raises:
        ValueError: If the state name is not supported by the SDK.
        google.api_core.exceptions.GoogleAPICallError: If the state update
            fails.
    """
    from google.cloud import aiplatform

    resolved_state = _execution_state(state)
    aiplatform.end_run(state=resolved_state)
    _LOGGER.info(
        "event=experiment_run_ended run=%s state=%s",
        getattr(run, "name", "unknown"),
        str(state).upper(),
    )


def update_experiment_run_state(run: Any, state: str) -> None:
    """Update an ExperimentRun state without ending the run.

    Args:
        run: Target ``aiplatform.ExperimentRun`` object.
        state: Vertex execution state name.

    Raises:
        ValueError: If the state name is not supported by the SDK.
        google.api_core.exceptions.GoogleAPICallError: If the state update
            fails.
    """
    resolved_state = _execution_state(state)
    run.update_state(state=resolved_state)
    _LOGGER.info(
        "event=experiment_run_state_updated run=%s state=%s",
        getattr(run, "name", "unknown"),
        str(state).upper(),
    )


def log_training_result(
    config: CapabilityConfig,
    run: Any,
    result: TrainingResult,
) -> Dict[str, Any]:
    """Log enabled training outputs to a Vertex AI ExperimentRun.

    Args:
        config: Validated capability configuration.
        run: Target ``aiplatform.ExperimentRun`` SDK object.
        result: Normalized training-result dictionary.

    Returns:
        A summary dictionary containing logged values and artifact references.

    Raises:
        ValueError: If Vertex rejects a configured metric or model payload.
        google.api_core.exceptions.GoogleAPICallError: If a Vertex API call
            fails.
    """
    output: Dict[str, Any] = {}
    logging_cfg = config["logging"]
    run_name = getattr(run, "name", "unknown")

    if logging_cfg["params"] and result["params"]:
        params = flatten_mapping(result["params"])
        run.log_params(params)
        output["params"] = params
        _LOGGER.info(
            "event=parameters_logged run=%s count=%d", run_name, len(params)
        )

    if logging_cfg["metrics"] and result["metrics"]:
        metrics = flatten_mapping(result["metrics"])
        run.log_metrics(metrics)
        output["metrics"] = metrics
        _LOGGER.info(
            "event=metrics_logged run=%s count=%d", run_name, len(metrics)
        )

    classification = result.get("classification_metrics")
    classification_cfg = logging_cfg["classification"]
    if classification_cfg["enabled"] and classification:
        metric_artifact = run.log_classification_metrics(
            display_name=classification_cfg["display_name"],
            labels=classification.get("labels"),
            matrix=classification.get("matrix"),
            fpr=classification.get("fpr"),
            tpr=classification.get("tpr"),
            threshold=classification.get("threshold"),
        )
        classification_resource = str(
            getattr(metric_artifact, "resource_name", metric_artifact)
        )
        output["classification_metrics"] = classification_resource
        _LOGGER.info(
            "event=classification_metrics_logged run=%s resource_name=%s",
            run_name,
            classification_resource,
        )

    if logging_cfg["time_series"]["enabled"]:
        time_series_points = result.get("time_series_metrics", [])
        for point in time_series_points:
            run.log_time_series_metrics(
                metrics={
                    key: float(value)
                    for key, value in point["metrics"].items()
                },
                step=point.get("step"),
            )
        output["time_series_points"] = len(time_series_points)
        _LOGGER.info(
            "event=time_series_metrics_logged run=%s points=%d",
            run_name,
            len(time_series_points),
        )

    if logging_cfg["model"]["enabled"]:
        model_output = log_model(
            config,
            run,
            result["model"],
            input_example=result.get("input_example"),
            framework=result.get("framework"),
            framework_version=result.get("framework_version"),
        )
        output["model"] = model_output
        _LOGGER.info(
            "event=model_logged run=%s mode=%s resource_name=%s uri=%s",
            run_name,
            model_output.get("mode"),
            model_output.get("resource_name"),
            model_output.get("uri"),
        )

    return output
