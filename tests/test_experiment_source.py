"""Experiment source selection, native/artifact, champion, and latest tests."""

from datetime import datetime, timezone

import pytest

from mlops.model_registry.config.config import ModelRegistrySourceError
from mlops.model_registry.utils.experiment_source import resolve_experiment_sources


class MetadataArtifact:
    """Unsupported model artifact associated with an ExperimentRun."""

    schema_title = "system.Model"

    def __init__(self, artifact_id, uri):
        self.resource_name = f"metadata/artifacts/{artifact_id}"
        self.display_name = artifact_id
        self.uri = uri
        self.metadata = {"framework": "lightgbm", "serializer": "pickle"}


def workflow(mode="completed_runs"):
    return {
        "source": {"type": "experiment", "experiment_name": "exp", "selection": {"mode": mode}},
        "identity": {
            "fields": {"entity": {"parameter_keys": ["entity"]}},
            "model_id_template": "model-{entity}",
            "display_name_template": "model {entity}",
        },
        "experiment_source": {
            "artifact_uri_param_keys": ["model.uri"],
            "framework_param_keys": ["model.framework", "framework"],
            "framework_version_param_keys": ["model.framework_version"],
            "payload_format_param_keys": ["model.payload_format"],
            "serializer_param_keys": ["model.serializer", "serializer"],
            "metadata_artifacts": {
                "strategy": "artifact_id",
                "schema_titles": ["system.Model"],
                "artifact_id_param_keys": ["model.artifact_id"],
            },
            "multiple_models": {"strategy": "error"},
        },
    }


def test_completed_runs_can_keep_latest_per_identity(fake_registry_backend) -> None:
    old = {"run_name": "old", "state": "COMPLETE", "params": {"entity": "a", "model.uri": "gs://old"}, "create_time": datetime(2024, 1, 1, tzinfo=timezone.utc)}
    new = {"run_name": "new", "state": "COMPLETE", "params": {"entity": "a", "model.uri": "gs://new"}, "create_time": datetime(2025, 1, 1, tzinfo=timezone.utc)}
    fake_registry_backend.rows["exp"] = [old, new, {"run_name": "bad", "state": "FAILED", "params": {}}]
    config = workflow()
    config["source"]["selection"]["latest_per_model_identity"] = True
    sources = resolve_experiment_sources(fake_registry_backend, config)
    assert [source.experiment_run_name for source in sources] == ["new"]


def test_champion_requires_unique_match(fake_registry_backend) -> None:
    fake_registry_backend.rows["exp"] = [
        {"run_name": "a", "state": "COMPLETE", "params": {"entity": "a", "selection.stage": "champion"}},
        {"run_name": "b", "state": "COMPLETE", "params": {"entity": "a", "selection.stage": "champion"}},
    ]
    config = workflow("champion")
    config["source"]["selection"].update({"stage_param_key": "selection.stage", "champion_value": "champion", "require_unique_champion": True})
    with pytest.raises(ModelRegistrySourceError, match="multiple champion"):
        resolve_experiment_sources(fake_registry_backend, config)


def test_specific_run_discovers_native_model(fake_registry_backend) -> None:
    marker = object()
    fake_registry_backend.rows["exp"] = [{"run_name": "chosen", "state": "COMPLETE", "params": {"entity": "a", "model.framework": "sklearn"}, "experiment_models": [marker]}]
    config = workflow("specific_run")
    config["source"]["selection"]["run_name"] = "chosen"
    assert resolve_experiment_sources(fake_registry_backend, config)[0].experiment_model is marker


def test_unsupported_run_resolves_exact_metadata_store_artifact(fake_registry_backend) -> None:
    selected = MetadataArtifact("model-one", "gs://experiments/model-one.pkl")
    unrelated = MetadataArtifact("model-two", "gs://experiments/model-two.pkl")
    fake_registry_backend.rows["exp"] = [
        {
            "run_name": "chosen",
            "state": "COMPLETE",
            "params": {"entity": "a", "model.artifact_id": "model-one"},
            "artifacts": [unrelated, selected],
        }
    ]
    source = resolve_experiment_sources(fake_registry_backend, workflow())[0]
    assert source.artifact_uri == "gs://experiments/model-one.pkl"
    assert source.framework == "lightgbm"
    assert source.metadata["model_artifact_resource_name"].endswith("/model-one")
