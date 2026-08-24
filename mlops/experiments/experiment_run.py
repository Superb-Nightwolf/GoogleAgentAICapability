"""Orchestration of one independently trackable training candidate."""

from __future__ import annotations

import logging
from types import ModuleType
from typing import Any

from mlops.experiments.config.config import ExperimentRuntime, RunOutcome
from mlops.experiments.utils.experiment_autolog import autologging
from mlops.experiments.utils.artifact_utils import log_artifacts
from mlops.experiments.utils.logger import event
from mlops.experiments.utils.model_logging import log_model
from mlops.experiments.utils.naming import build_run_name, sanitize_resource_id
from mlops.experiments.utils.types import normalize_training_result
from mlops.experiments.utils.vertex_experiment import ExperimentBackend
from mlops.experiments.utils.vertex_experiment_run import end_tracking_run, log_result_values, start_tracking_run

LOGGER = logging.getLogger(__name__)


def build_runtime(
    *,
    experiment_key: str,
    experiment_config: dict[str, Any],
    prepared: dict[str, Any],
    environment: str,
    run_id: str | None,
) -> ExperimentRuntime:
    """Resolve one candidate into immutable generic runtime values.

    Prepared values own the meaning of iteration, entity, scope, and payload;
    the generic layer uses only configured naming fields and metadata.
    """

    if not isinstance(prepared, dict):
        raise ValueError("each prepared run must be a dictionary")
    experiment_name = sanitize_resource_id(experiment_config["name"])
    run_name = build_run_name(experiment_config, prepared)
    artifacts = experiment_config.get("artifacts", {})
    return ExperimentRuntime(
        experiment_key=experiment_key,
        experiment_name=experiment_name,
        run_name=run_name,
        environment=environment,
        adapter_name=experiment_config["adapter"],
        configured_framework=experiment_config.get("framework"),
        iteration=prepared.get("iteration"),
        run_id=run_id,
        prepared=prepared,
        experiment_config=experiment_config,
        artifact_root=artifacts.get("root_uri"),
    )


def resolve_framework(configured: str | None, returned: str | None, *, strict: bool = False) -> str | None:
    """Resolve a framework mismatch using adapter-returned value precedence.

    The adapter sees the actual trained object and therefore wins by default.
    Strict mode converts a mismatch into an error.
    """

    if configured and returned and configured.lower() != returned.lower():
        message = f"configured framework '{configured}' differs from adapter framework '{returned}'"
        if strict:
            raise ValueError(message)
        LOGGER.warning("event=framework_mismatch message=%r precedence=adapter", message)
    return returned or configured


def execute_run(
    backend: ExperimentBackend,
    adapter: ModuleType,
    runtime: ExperimentRuntime,
    *,
    write_outputs: bool,
) -> RunOutcome:
    """Train, normalize, and log exactly one prepared candidate.

    Any failure after run creation attempts to terminate the Vertex run as
    ``FAILED``. A run reaches ``COMPLETE`` only after every enabled logging
    operation succeeds.
    """

    session = start_tracking_run(backend, runtime)
    try:
        event(LOGGER, "training_started", experiment_key=runtime.experiment_key, run_name=runtime.run_name)
        autolog_config = runtime.experiment_config.get("logging", {}).get("autolog", {})
        with autologging(backend, runtime.configured_framework, autolog_config):
            raw_result = adapter.train_run(runtime.prepared, write_outputs=write_outputs)
        result = normalize_training_result(raw_result)
        effective_framework = resolve_framework(
            runtime.configured_framework,
            result.framework,
            strict=bool(runtime.experiment_config.get("strict_framework", False)),
        )
        log_result_values(backend, session, runtime, result, effective_framework=effective_framework)
        event(LOGGER, "model_logging_started", run_name=runtime.run_name)
        model_metadata = log_model(backend, session, runtime, result)
        if model_metadata:
            # Persist the cross-capability handoff contract on the run so an
            # independent Registry process can reuse the exact model artifact.
            if runtime.experiment_config.get("logging", {}).get("params", True):
                backend.log_params(
                    session,
                    {
                        f"model.{key}": value
                        for key, value in model_metadata.items()
                        if key != "native_error" and value is not None
                    },
                )
            event(LOGGER, "model_logged", run_name=runtime.run_name, mode=model_metadata["mode"])
        artifact_metadata = log_artifacts(backend, session, runtime, result.artifacts)
        if artifact_metadata:
            event(LOGGER, "artifacts_logged", run_name=runtime.run_name, count=len(artifact_metadata))
        end_tracking_run(backend, session, "COMPLETE")
        return RunOutcome(
            run_name=runtime.run_name,
            state="COMPLETE",
            model_logging=model_metadata,
            artifact_logging=artifact_metadata,
        )
    except Exception as exc:
        try:
            end_tracking_run(backend, session, "FAILED")
        except Exception:
            LOGGER.exception("event=failed_run_state_update run_name=%r", runtime.run_name)
        raise RuntimeError(f"run '{runtime.run_name}' failed: {exc}") from exc
