"""Credential-free test doubles shared by the unit test suite."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from mlops.experiments.utils.vertex_experiment import VertexRunSession


@dataclass
class FakeResource:
    """Small stand-in for a Vertex resource returned by logging calls."""

    resource_name: str = "resources/fake"
    uri: str | None = None


class FakeBackend:
    """In-memory implementation of the generic ExperimentBackend protocol."""

    def __init__(self) -> None:
        self.initialized: dict[str, Any] | None = None
        self.experiments: list[str] = []
        self.started: list[VertexRunSession] = []
        self.params: list[dict[str, Any]] = []
        self.metrics: list[dict[str, float]] = []
        self.time_series: list[tuple[Any, dict[str, float]]] = []
        self.classification: list[dict[str, Any]] = []
        self.ended: list[tuple[str, str]] = []
        self.rows: list[dict[str, Any]] = []
        self.marked: list[tuple[str, dict[str, Any]]] = []
        self.native_error: Exception | None = None

    def initialize(self, vertex_config: dict[str, Any]) -> None:
        self.initialized = vertex_config

    def get_or_create_experiment(self, name: str, config: dict[str, Any]) -> object:
        self.experiments.append(name)
        return object()

    def start_run(
        self,
        experiment_name: str,
        run_name: str,
        *,
        resume: bool = False,
        tensorboard: str | None = None,
    ) -> VertexRunSession:
        session = VertexRunSession(experiment_name, run_name)
        self.started.append(session)
        return session

    def log_params(self, session: VertexRunSession, params: dict[str, Any]) -> None:
        self.params.append(params)

    def log_metrics(self, session: VertexRunSession, metrics: dict[str, float]) -> None:
        self.metrics.append(metrics)

    def log_time_series_metrics(self, session: VertexRunSession, metrics: dict[str, float], step: Any) -> None:
        self.time_series.append((step, metrics))

    def log_classification_metrics(self, session: VertexRunSession, payload: dict[str, Any]) -> None:
        self.classification.append(payload)

    def log_native_model(self, session: VertexRunSession, model: Any, artifact_id: str, input_example: Any = None) -> FakeResource:
        if self.native_error:
            raise self.native_error
        return FakeResource("resources/native-model", "gs://native/model")

    def create_model_artifact(self, session: VertexRunSession, artifact_id: str, uri: str, metadata: dict[str, Any]) -> FakeResource:
        return FakeResource("resources/metadata-artifact", uri)

    def create_artifact(self, session: VertexRunSession, display_name: str, uri: str, schema_title: str, metadata: dict[str, Any]) -> FakeResource:
        return FakeResource("resources/artifact", uri)

    def end_run(self, session: VertexRunSession, state: str) -> None:
        self.ended.append((session.run_name, state))

    def list_runs(self, experiment_name: str) -> list[dict[str, Any]]:
        return self.rows

    def mark_run(self, experiment_name: str, run_name: str, params: dict[str, Any]) -> None:
        self.marked.append((run_name, params))


@pytest.fixture
def fake_backend() -> FakeBackend:
    """Return a fresh backend for each test."""

    return FakeBackend()


@pytest.fixture
def valid_config() -> dict[str, Any]:
    """Return the smallest fully resolved, valid suite configuration."""

    return {
        "vertex_ai": {"project_id": "test-project", "location": "us-central1"},
        "execution": {"environment": "test"},
        "experiments": {
            "model_a": {
                "name": "model-a",
                "adapter": "generic_adapter",
                "framework": "sklearn",
                "enabled": True,
                "logging": {"model": {"enabled": False, "strategy": "auto", "fallback_to_artifact": False}},
                "selection": {"enabled": False},
            }
        },
    }


class FakeRegisteredModel:
    """High-level Registry model stand-in with version properties."""

    def __init__(self, model_id: str, version_id: str, aliases: list[str] | None = None) -> None:
        self.name = model_id
        self.resource_name = f"projects/test/locations/us/models/{model_id}"
        self.version_id = version_id
        self.version_aliases = list(aliases or [])
        self.versioned_resource_name = f"{self.resource_name}@{version_id}"
        self.display_name = model_id
        self.description = None
        self.labels = {}
        self.uri = None
        self.version_description = None
        self.create_time = None
        self.update_time = None
        self.version_create_time = None
        self.version_update_time = None
        self.evaluations: list[Any] = []


class FakeExperimentModel:
    """Native ExperimentModel marker used by Registry tests."""

    artifact_id = "native-artifact"
    uri = "gs://experiment/native"


class FakeRegistryBackend:
    """In-memory backend covering high-level Registry behavior without GCP."""

    def __init__(self) -> None:
        self.initialized = None
        self.available_experiments: list[Any] = []
        self.rows: dict[str, list[dict[str, Any]]] = {}
        self.models: dict[str, list[FakeRegisteredModel]] = {}
        self.native_calls: list[dict[str, Any]] = []
        self.upload_calls: list[dict[str, Any]] = []
        self.copy_calls: list[dict[str, Any]] = []
        self.external_artifact_calls: list[dict[str, Any]] = []

    def initialize(self, config):
        self.initialized = config

    def list_experiment_runs(self, experiment_name):
        return self.rows.get(experiment_name, [])

    def list_experiments(self, filter_value=None):
        """Return configured discovery objects without applying a fake filter."""

        return list(self.available_experiments)

    def get_model_or_none(self, model_id, version=None):
        versions = self.models.get(model_id, [])
        return versions[-1] if versions else None

    def list_versions(self, model_id):
        return list(self.models.get(model_id, []))

    def _commit(self, kwargs):
        parent = kwargs.get("parent_model")
        model_id = kwargs.get("model_id") or str(parent).split("/")[-1]
        version_id = str(len(self.models.get(model_id, [])) + 1)
        model = FakeRegisteredModel(model_id, version_id, kwargs.get("version_aliases"))
        model.display_name = kwargs.get("display_name", model_id)
        model.description = kwargs.get("description")
        model.labels = dict(kwargs.get("labels") or {})
        model.uri = kwargs.get("artifact_uri")
        model.version_description = kwargs.get("version_description")
        self.models.setdefault(model_id, []).append(model)
        return model

    def register_experiment_model(self, experiment_model, kwargs):
        self.native_calls.append(kwargs)
        return self._commit(kwargs)

    def upload_model(self, kwargs):
        self.upload_calls.append(kwargs)
        return self._commit(kwargs)

    def create_external_model_artifact(self, artifact_id, uri, schema_title, metadata):
        call = {
            "artifact_id": artifact_id,
            "uri": uri,
            "schema_title": schema_title,
            "metadata": metadata,
        }
        self.external_artifact_calls.append(call)
        return FakeResource(f"metadata/{artifact_id}", uri)

    def get_model(self, model_name, version=None):
        versions = self.models[model_name]
        if version is None or version == "default":
            return versions[-1]
        for item in versions:
            if item.version_id == str(version) or version in item.version_aliases:
                return item
        raise KeyError(version)

    def list_models(self, *, filter=None, order_by=None):
        return [versions[-1] for versions in self.models.values() if versions]

    def update_model(self, model, config):
        for key, value in config.items():
            if value is not None:
                setattr(model, key, value)
        return model

    def list_evaluations(self, model):
        return model.evaluations

    def get_evaluation(self, model, evaluation_id):
        return next((item for item in model.evaluations if item.get("id") == evaluation_id), None)

    def copy_model(self, model, config):
        self.copy_calls.append(config)
        return FakeRegisteredModel(config.get("destination_model_id", "copied"), "1", [])


@pytest.fixture
def fake_registry_backend() -> FakeRegistryBackend:
    """Return a credential-free Model Registry backend."""

    return FakeRegistryBackend()


@pytest.fixture
def valid_registry_config(tmp_path) -> dict[str, Any]:
    """Return a small fully resolved external-artifact Registry suite."""

    return {
        "vertex_ai": {"project_id": "test-project", "location": "us-central1"},
        "registry": {"artifact_root_uri": str(tmp_path / "registry")},
        "execution": {"selected_workflows": None, "continue_on_workflow_failure": False},
        "registry_models": {
            "model_a": {
                "enabled": True,
                "continue_on_source_failure": False,
                "registration": {"enabled": True},
                "source": {
                    "type": "external",
                    "source_id": "source-v1",
                    "framework": "custom",
                    "input": {"mode": "artifact_uri", "artifact_uri": "gs://bucket/model/"},
                    "params": {"use_case": "quality"},
                },
                "identity": {
                    "fields": {"use_case": {"parameter_keys": ["use_case"], "fallback": "generic"}},
                    "model_id_template": "{use_case}-model",
                    "display_name_template": "{use_case} model",
                },
                "versioning": {
                    "mode": "auto",
                    "is_default_version": True,
                    "version_aliases": ["candidate"],
                    "idempotency": {
                        "enabled": True,
                        "alias_prefix": "source",
                        "skip_if_already_registered": True,
                    },
                },
                "metadata": {"description": "test", "labels": {"source": "{source_type}"}},
                "upload": {"sync": True, "serializer": "pickle"},
                "supported_frameworks": {},
                "unsupported_frameworks": {
                    "default": {"serving_container_image_uri": "example/image:latest"}
                },
                "experiment_source": {},
                "external_source": {
                    "logging": {
                        "enabled": True,
                        "artifact_id_template": "{model_id}-{source_alias}",
                        "schema_title": "system.Model",
                        "metadata": {},
                    }
                },
                "post_actions": {
                    "properties": {"enabled": True},
                    "evaluations": {"enabled": False},
                    "metadata_update": {"enabled": False},
                    "copy": {"enabled": False},
                },
            }
        },
        "management": {"list_models": {"enabled": False}, "inspect_models": []},
    }
