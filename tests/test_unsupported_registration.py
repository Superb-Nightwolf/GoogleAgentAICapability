"""Unsupported Experiment artifact reuse and serving validation tests."""

import pytest

from mlops.model_registry.utils.identity import derive_model_identity
from mlops.model_registry.utils.model_upload import register_source
from mlops.model_registry.utils.types import ModelSource


def test_experiment_artifact_uri_is_reused_without_serialization(fake_registry_backend, valid_registry_config) -> None:
    workflow = valid_registry_config["registry_models"]["model_a"]
    source = ModelSource("experiment", "exp:run", framework="custom", artifact_uri="gs://experiments/exact/model.pkl", params={"use_case": "quality"})
    identity = derive_model_identity(workflow["identity"], source)
    result, _ = register_source(fake_registry_backend, "model_a", workflow, source, identity, "gs://different-root")
    assert result.artifact_uri == "gs://experiments/exact/model.pkl"
    assert fake_registry_backend.upload_calls[0]["artifact_uri"] == result.artifact_uri


def test_artifact_route_requires_serving_image(fake_registry_backend, valid_registry_config) -> None:
    workflow = valid_registry_config["registry_models"]["model_a"]
    workflow["unsupported_frameworks"]["default"]["serving_container_image_uri"] = None
    source = ModelSource("external", "v", framework="unknown", artifact_uri="gs://b/m", params={"use_case": "quality"})
    identity = derive_model_identity(workflow["identity"], source)
    with pytest.raises(RuntimeError, match="serving_container_image_uri"):
        register_source(fake_registry_backend, "model_a", workflow, source, identity, "gs://root")


def test_external_supported_framework_can_use_configured_default_image(
    fake_registry_backend, valid_registry_config
) -> None:
    workflow = valid_registry_config["registry_models"]["model_a"]
    workflow["supported_frameworks"] = {"sklearn": {"enabled": True}}
    source = ModelSource(
        "external",
        "external-sklearn-v1",
        framework="sklearn",
        artifact_uri="gs://bucket/model-directory",
        params={"use_case": "quality"},
    )
    identity = derive_model_identity(workflow["identity"], source)

    register_source(
        fake_registry_backend,
        "model_a",
        workflow,
        source,
        identity,
        "gs://root",
    )

    assert fake_registry_backend.upload_calls[0]["serving_container_image_uri"] == (
        "example/image:latest"
    )


def test_external_model_logs_metadata_artifact_before_registry_upload(
    fake_registry_backend, valid_registry_config
) -> None:
    workflow = valid_registry_config["registry_models"]["model_a"]
    source = ModelSource(
        "external",
        "external-v1",
        framework="custom",
        artifact_uri="gs://external/model.pkl",
        serializer="pickle",
        params={"use_case": "quality"},
    )
    identity = derive_model_identity(workflow["identity"], source)
    result, _ = register_source(
        fake_registry_backend, "model_a", workflow, source, identity, "gs://root"
    )
    logged = fake_registry_backend.external_artifact_calls[0]
    assert logged["uri"] == "gs://external/model.pkl"
    assert logged["metadata"]["source_id"] == "external-v1"
    assert result.lineage_artifact_name.startswith("metadata/")
