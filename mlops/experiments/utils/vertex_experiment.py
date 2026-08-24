"""Injectable boundary around the Vertex AI SDK.

Keeping SDK calls in one class makes API drift visible and lets unit tests use a
small fake backend without installing credentials or contacting Google Cloud.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class VertexRunSession:
    """Opaque Vertex run handle used by generic orchestration code."""

    experiment_name: str
    run_name: str
    sdk_run: Any = None


class ExperimentBackend(Protocol):
    """Operations the generic capability requires from an experiment service."""

    def initialize(self, vertex_config: dict[str, Any]) -> None:
        """Initialize the service with shared project and location settings."""

    def get_or_create_experiment(self, name: str, config: dict[str, Any]) -> Any:
        """Resolve one logical experiment according to creation/reuse policy."""

    def start_run(
        self,
        experiment_name: str,
        run_name: str,
        *,
        resume: bool = False,
        tensorboard: str | None = None,
    ) -> VertexRunSession:
        """Start one independently trackable run and return its session."""

    def log_params(self, session: VertexRunSession, params: dict[str, Any]) -> None:
        """Log sanitized scalar parameters to a run."""

    def log_metrics(self, session: VertexRunSession, metrics: dict[str, float]) -> None:
        """Log sanitized scalar metrics to a run."""

    def log_time_series_metrics(self, session: VertexRunSession, metrics: dict[str, float], step: Any) -> None:
        """Log one configured time-series metric point."""

    def log_classification_metrics(self, session: VertexRunSession, payload: dict[str, Any]) -> None:
        """Log a validated confusion-matrix and optional ROC payload."""

    def log_native_model(self, session: VertexRunSession, model: Any, artifact_id: str, input_example: Any = None) -> Any:
        """Log a framework object using the service's native model support."""

    def create_model_artifact(self, session: VertexRunSession, artifact_id: str, uri: str, metadata: dict[str, Any]) -> Any:
        """Create and associate a serialized model metadata artifact."""

    def create_artifact(self, session: VertexRunSession, display_name: str, uri: str, schema_title: str, metadata: dict[str, Any]) -> Any:
        """Create and associate an arbitrary adapter-provided artifact."""

    def end_run(self, session: VertexRunSession, state: str) -> None:
        """End a session with an explicit terminal state."""

    def list_runs(self, experiment_name: str) -> list[dict[str, Any]]:
        """Return comparable run values as plain dictionaries."""

    def mark_run(self, experiment_name: str, run_name: str, params: dict[str, Any]) -> None:
        """Write champion/challenger parameters to a historical run."""


class VertexAIBackend:
    """Default backend implemented with ``google.cloud.aiplatform`` globals.

    Vertex Experiment logging uses a process-level active run, so the driver
    executes runs sequentially within one process. Horizontal parallelism can
    be achieved by launching separate driver processes per experiment.
    """

    def __init__(self) -> None:
        """Create an uninitialized backend with lazy SDK import state."""

        self._aiplatform: Any = None
        self._vertex_config: dict[str, Any] = {}
        self._experiment_configs: dict[str, dict[str, Any]] = {}

    @property
    def sdk(self) -> Any:
        """Lazily import and return the Vertex SDK module."""

        if self._aiplatform is None:
            try:
                from google.cloud import aiplatform
            except ImportError as exc:
                raise RuntimeError(
                    "google-cloud-aiplatform is required for live Vertex execution"
                ) from exc
            self._aiplatform = aiplatform
        return self._aiplatform

    def initialize(self, vertex_config: dict[str, Any]) -> None:
        """Initialize Vertex using only configured shared values."""

        self._vertex_config = dict(vertex_config)
        kwargs = {
            "project": vertex_config["project_id"],
            "location": vertex_config["location"],
        }
        if vertex_config.get("staging_bucket"):
            kwargs["staging_bucket"] = vertex_config["staging_bucket"]
        self.sdk.init(**kwargs)

    def _activate_experiment(self, experiment_name: str) -> None:
        """Set the process-level active experiment required by SDK logging APIs."""

        config = self._experiment_configs.get(experiment_name, {})
        kwargs = {
            "project": self._vertex_config["project_id"],
            "location": self._vertex_config["location"],
            "experiment": experiment_name,
            # Passing False is essential: omitting this argument or passing
            # None makes the Vertex SDK create/use the default TensorBoard.
            "experiment_tensorboard": config.get("tensorboard_resource", False),
        }
        if self._vertex_config.get("staging_bucket"):
            kwargs["staging_bucket"] = self._vertex_config["staging_bucket"]
        if config.get("description"):
            kwargs["experiment_description"] = config["description"]
        self.sdk.init(**kwargs)

    def get_or_create_experiment(self, name: str, config: dict[str, Any]) -> Any:
        """Return an existing Experiment or create it when allowed."""

        self._experiment_configs[name] = dict(config)
        if config.get("create_if_missing", True):
            if config.get("reuse_if_exists", True):
                experiment = self.sdk.Experiment.get_or_create(
                    experiment_name=name,
                    description=config.get("description"),
                )
            else:
                experiment = self.sdk.Experiment.create(
                    experiment_name=name,
                    description=config.get("description"),
                )
        else:
            experiment = self.sdk.Experiment.get(experiment_name=name)
            if experiment is None:
                raise RuntimeError(f"Vertex Experiment '{name}' does not exist")
        tensorboard = config.get("tensorboard_resource", False)
        if (
            isinstance(tensorboard, str)
            and tensorboard
            and not getattr(experiment, "backing_tensorboard_resource_name", None)
        ):
            experiment.assign_backing_tensorboard(tensorboard)
        return experiment

    def start_run(
        self,
        experiment_name: str,
        run_name: str,
        *,
        resume: bool = False,
        tensorboard: str | None = None,
    ) -> VertexRunSession:
        """Start or resume an active SDK ExperimentRun."""

        self._activate_experiment(experiment_name)
        kwargs: dict[str, Any] = {"run": run_name, "resume": resume}
        if tensorboard:
            kwargs["tensorboard"] = tensorboard
        sdk_run = self.sdk.start_run(**kwargs)
        return VertexRunSession(experiment_name, run_name, sdk_run)

    def log_params(self, session: VertexRunSession, params: dict[str, Any]) -> None:
        """Log scalar parameters to the active run."""

        self.sdk.log_params(params)

    def log_metrics(self, session: VertexRunSession, metrics: dict[str, float]) -> None:
        """Log scalar metrics to the active run."""

        self.sdk.log_metrics(metrics)

    def log_time_series_metrics(self, session: VertexRunSession, metrics: dict[str, float], step: Any) -> None:
        """Log one time-series point to the active run."""

        self.sdk.log_time_series_metrics(metrics=metrics, step=step)

    def log_classification_metrics(self, session: VertexRunSession, payload: dict[str, Any]) -> None:
        """Log a confusion matrix and optional ROC curve to the active run."""

        display_name = payload.get("display_name", "classification-metrics")
        self.sdk.log_classification_metrics(
            labels=payload["labels"],
            matrix=payload["matrix"],
            fpr=payload.get("fpr"),
            tpr=payload.get("tpr"),
            threshold=payload.get("threshold"),
            display_name=display_name,
        )

    def log_native_model(
        self,
        session: VertexRunSession,
        model: Any,
        artifact_id: str,
        input_example: Any = None,
    ) -> Any:
        """Use Vertex native model logging for a supported model object."""

        kwargs = {"model": model, "artifact_id": artifact_id}
        if input_example is not None:
            kwargs["input_example"] = input_example
        return self.sdk.log_model(**kwargs)

    def create_model_artifact(
        self,
        session: VertexRunSession,
        artifact_id: str,
        uri: str,
        metadata: dict[str, Any],
    ) -> Any:
        """Create a Vertex ML Metadata model artifact for a serialized model."""

        artifact = self.sdk.Artifact.create(
            schema_title="system.Model",
            display_name=artifact_id,
            uri=uri,
            metadata=metadata,
        )
        self._associate_artifact(session, artifact)
        return artifact

    def create_artifact(
        self,
        session: VertexRunSession,
        display_name: str,
        uri: str,
        schema_title: str,
        metadata: dict[str, Any],
    ) -> Any:
        """Create a configured ML Metadata artifact and associate it to the run."""

        artifact = self.sdk.Artifact.create(
            schema_title=schema_title,
            display_name=display_name,
            uri=uri,
            metadata=metadata,
        )
        self._associate_artifact(session, artifact)
        return artifact

    def _associate_artifact(self, session: VertexRunSession, artifact: Any) -> None:
        """Associate an ML Metadata artifact with the ExperimentRun context."""

        from google.cloud import aiplatform_v1

        endpoint = f"{self._vertex_config['location']}-aiplatform.googleapis.com"
        client = aiplatform_v1.MetadataServiceClient(client_options={"api_endpoint": endpoint})
        client.add_context_artifacts_and_executions(
            request={
                "context": session.sdk_run.resource_name,
                "artifacts": [artifact.resource_name],
            }
        )

    def end_run(self, session: VertexRunSession, state: str) -> None:
        """End the active run, preserving an explicit terminal state when supported."""

        state_value = getattr(self.sdk.gapic.Execution.State, state)
        self.sdk.end_run(state=state_value)

    def list_runs(self, experiment_name: str) -> list[dict[str, Any]]:
        """Return ExperimentRun rows as plain dictionaries."""

        frame = self.sdk.Experiment(experiment_name=experiment_name).get_data_frame(include_time_series=False)
        return frame.to_dict(orient="records")

    def mark_run(self, experiment_name: str, run_name: str, params: dict[str, Any]) -> None:
        """Resume a historical run, write selection parameters, and end it."""

        session = self.start_run(experiment_name, run_name, resume=True)
        try:
            self.log_params(session, params)
        finally:
            self.end_run(session, "COMPLETE")
