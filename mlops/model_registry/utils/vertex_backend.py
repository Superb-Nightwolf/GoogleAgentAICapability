"""Injectable high-level Vertex AI SDK boundary for Model Registry operations."""

from __future__ import annotations

from typing import Any


class VertexRegistryBackend:
    """High-level ``google.cloud.aiplatform`` implementation with lazy imports."""

    def __init__(self) -> None:
        """Create an uninitialized backend suitable for dependency injection."""

        self._sdk: Any = None
        self.vertex_config: dict[str, Any] = {}

    @property
    def sdk(self) -> Any:
        """Import the high-level SDK only for a live execution."""

        if self._sdk is None:
            try:
                from google.cloud import aiplatform
            except ImportError as exc:
                raise RuntimeError("google-cloud-aiplatform is required for live Registry execution") from exc
            self._sdk = aiplatform
        return self._sdk

    def initialize(self, config: dict[str, Any]) -> None:
        """Initialize Vertex with Application Default Credentials and config."""

        self.vertex_config = dict(config)
        kwargs = {"project": config["project_id"], "location": config["location"]}
        if config.get("staging_bucket"):
            kwargs["staging_bucket"] = config["staging_bucket"]
        self.sdk.init(**kwargs)

    def list_experiment_runs(self, experiment_name: str) -> list[dict[str, Any]]:
        """Return enriched ExperimentRun rows using only high-level SDK objects."""

        normalized: list[dict[str, Any]] = []
        for run in self.sdk.ExperimentRun.list(experiment=experiment_name):
            run_name = getattr(run, "name", None) or getattr(run, "resource_id", None)
            if not run_name:
                continue
            executions = run.get_executions()
            create_time = getattr(executions[0], "create_time", None) if executions else None
            # ExperimentRun.state is an SDK enum whose string representation
            # can be numeric. get_state() is the stable public text contract
            # (for example COMPLETE) used by Registry selection policies.
            get_state = getattr(run, "get_state", None)
            state = get_state() if callable(get_state) else getattr(run, "state", None)
            state = getattr(state, "name", state)
            normalized.append(
                {
                    "run_name": str(run_name),
                    "state": state,
                    "create_time": create_time,
                    "params": dict(run.get_params()),
                    "metrics": dict(run.get_metrics()),
                    "experiment_models": list(run.get_experiment_models()),
                    "artifacts": list(run.get_artifacts()),
                    "metadata": {"experiment_run_resource_name": getattr(run, "resource_name", None)},
                }
            )
        return normalized

    def list_experiments(self, filter_value: str | None = None) -> list[Any]:
        """List visible Experiments through the high-level SDK discovery API."""

        return list(self.sdk.Experiment.list(filter=filter_value))

    def get_model_or_none(self, model_id: str, version: str | None = None) -> Any | None:
        """Retrieve a logical model/version, returning null only for NotFound."""

        try:
            return self.sdk.Model(model_name=model_id, version=version)
        except Exception as exc:
            if exc.__class__.__name__ == "NotFound":
                return None
            raise

    def list_versions(self, model_id: str) -> list[Any]:
        """List versions of one logical model through the high-level registry."""

        registry = self.sdk.models.ModelRegistry(model=model_id)
        return list(registry.list_versions())

    def register_experiment_model(self, experiment_model: Any, kwargs: dict[str, Any]) -> Any:
        """Register an existing ExperimentModel without re-serialization."""

        return experiment_model.register_model(**kwargs)

    def upload_model(self, kwargs: dict[str, Any]) -> Any:
        """Upload an existing artifact through high-level ``Model.upload``."""

        return self.sdk.Model.upload(**kwargs)

    def create_external_model_artifact(
        self,
        artifact_id: str,
        uri: str,
        schema_title: str,
        metadata: dict[str, Any],
    ) -> Any:
        """Log external-source lineage as a high-level ML Metadata Artifact.

        External models have no ExperimentRun context. This creates a standalone
        model artifact before Registry upload so their source URI, serializer,
        framework, and stable source ID remain discoverable.
        """

        try:
            return self.sdk.Artifact.create(
                resource_id=artifact_id,
                schema_title=schema_title,
                display_name=artifact_id,
                uri=uri,
                metadata=metadata,
            )
        except Exception as exc:
            if exc.__class__.__name__ == "AlreadyExists":
                return self.sdk.Artifact(artifact_name=artifact_id)
            raise

    def list_models(self, *, filter: str | None = None, order_by: str | None = None) -> list[Any]:
        """List logical models with high-level filter/order support."""

        return list(self.sdk.Model.list(filter=filter, order_by=order_by))

    def get_model(self, model_name: str, version: str | None = None) -> Any:
        """Retrieve default, numeric, or aliased version."""

        return self.sdk.Model(model_name=model_name, version=version)

    def update_model(self, model: Any, config: dict[str, Any]) -> Any:
        """Update configured display name, description, and labels."""

        kwargs = {key: config[key] for key in ("display_name", "description", "labels") if config.get(key) is not None}
        return model.update(**kwargs) if kwargs else model

    def list_evaluations(self, model: Any) -> list[Any]:
        """Retrieve existing evaluations; this does not generate evaluations."""

        return list(model.list_model_evaluations())

    def get_evaluation(self, model: Any, evaluation_id: str) -> Any | None:
        """Retrieve one existing evaluation by ID."""

        return model.get_model_evaluation(evaluation_id=evaluation_id)

    def copy_model(self, model: Any, config: dict[str, Any]) -> Any:
        """Copy within SDK-supported scope using high-level ``Model.copy``."""

        kwargs = {
            key: config[key]
            for key in (
                "destination_location",
                "destination_model_id",
                "destination_parent_model",
                "encryption_spec_key_name",
            )
            if config.get(key) is not None
        }
        return model.copy(**kwargs)
