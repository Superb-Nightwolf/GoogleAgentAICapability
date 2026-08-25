"""Actionable Model Registry configuration validation tests."""

import pytest

from mlops.model_registry.config.config import ConfigurationError
from mlops.model_registry.config.config import DEFAULT_CONFIG_PATH
from mlops.model_registry.utils.config_loader import load_config
from mlops.model_registry.utils.config_validator import select_workflow_keys, validate_config


def test_valid_registry_config_passes(valid_registry_config) -> None:
    validate_config(valid_registry_config)


def test_external_mode_requires_matching_value(valid_registry_config) -> None:
    valid_registry_config["registry_models"]["model_a"]["source"]["input"] = {"mode": "local_path"}
    with pytest.raises(ConfigurationError, match="local_path"):
        validate_config(valid_registry_config)


def test_unknown_config_selected_workflow_fails(valid_registry_config) -> None:
    valid_registry_config["execution"]["selected_workflows"] = ["missing"]
    with pytest.raises(ConfigurationError, match="unknown registry workflow"):
        select_workflow_keys(valid_registry_config)


def test_shipped_registry_config_preflight() -> None:
    config = load_config(DEFAULT_CONFIG_PATH, {})
    validate_config(config)
    assert select_workflow_keys(config) == ["sklearn_model"]
    assert config["vertex_ai"] == {
        "project_id": "p-636-np-udp-adt-ds-operations",
        "location": "us-central1",
        "staging_bucket": "gs://gcp-gcs-636-np-udp-adt-ds-operations-staging-bucket",
    }
    assert config["registry"]["artifact_root_uri"] == (
        "gs://gcp-gcs-636-np-udp-adt-ds-operations-staging-bucket/mlops/registry"
    )
    image_uri = (
        "us-docker.pkg.dev/gcp-prj-images/gcp-gar-repo-dscoe/mlops-coe/"
        "mlops/adt/mlops-vertex-ai-custom-prediction:20260825-051134"
    )
    lightgbm = config["registry_models"]["lightgbm_model"]
    assert (
        lightgbm["unsupported_frameworks"]["lightgbm"]["serving_container_image_uri"]
        == image_uri
    )
    external = config["registry_models"]["external_model"]
    assert external["source"]["input"]["artifact_uri"] == (
        "gs://gcp-gcs-636-np-udp-adt-ds-operations-staging-bucket/"
        "mlops/registry/external-model/model.pkl"
    )
    assert (
        external["unsupported_frameworks"]["default"]["serving_container_image_uri"]
        == image_uri
    )


def test_shipped_lightgbm_image_allows_optional_environment_override() -> None:
    image_uri = "us-docker.pkg.dev/example/repository/lightgbm:test"
    config = load_config(DEFAULT_CONFIG_PATH, {"LIGHTGBM_SERVING_IMAGE_URI": image_uri})
    lightgbm = config["registry_models"]["lightgbm_model"]
    assert (
        lightgbm["unsupported_frameworks"]["lightgbm"]["serving_container_image_uri"]
        == image_uri
    )


def test_shipped_registry_cloud_defaults_allow_environment_overrides() -> None:
    config = load_config(
        DEFAULT_CONFIG_PATH,
        {
            "VERTEX_PROJECT_ID": "override-project",
            "VERTEX_STAGING_BUCKET": "gs://override-bucket",
            "MODEL_REGISTRY_ARTIFACT_ROOT": "gs://override-bucket/registry",
            "EXTERNAL_MODEL_ARTIFACT_URI": "gs://override-bucket/source/model.pkl",
            "EXTERNAL_MODEL_SERVING_IMAGE_URI": "us-docker.pkg.dev/example/image:test",
        },
    )
    assert config["vertex_ai"]["project_id"] == "override-project"
    assert config["vertex_ai"]["staging_bucket"] == "gs://override-bucket"
    assert config["registry"]["artifact_root_uri"] == "gs://override-bucket/registry"
    external = config["registry_models"]["external_model"]
    assert external["source"]["input"]["artifact_uri"] == (
        "gs://override-bucket/source/model.pkl"
    )
    assert (
        external["unsupported_frameworks"]["default"]["serving_container_image_uri"]
        == "us-docker.pkg.dev/example/image:test"
    )
