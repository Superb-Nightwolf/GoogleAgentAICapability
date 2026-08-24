"""Native ExperimentModel direct-registration test."""

from mlops.model_registry.utils.identity import derive_model_identity
from mlops.model_registry.utils.model_upload import register_source
from mlops.model_registry.utils.types import ModelSource


def test_native_experiment_model_registers_without_artifact_upload(fake_registry_backend, valid_registry_config) -> None:
    workflow = valid_registry_config["registry_models"]["model_a"]
    source = ModelSource("experiment", "exp:run", framework="sklearn", experiment_model=object(), params={"use_case": "quality"})
    identity = derive_model_identity(workflow["identity"], source)
    result, _ = register_source(fake_registry_backend, "model_a", workflow, source, identity, "gs://root")
    assert result.mode == "experiment_model"
    assert len(fake_registry_backend.native_calls) == 1
    assert fake_registry_backend.upload_calls == []


def test_native_experiment_model_accepts_custom_serving_image(
    fake_registry_backend, valid_registry_config
) -> None:
    workflow = valid_registry_config["registry_models"]["model_a"]
    workflow["supported_frameworks"] = {
        "sklearn": {
            "enabled": True,
            "serving_container_image_uri": "us-docker.pkg.dev/project/repo/sklearn:1.9",
        }
    }
    source = ModelSource(
        "experiment",
        "exp:run",
        framework="sklearn",
        experiment_model=object(),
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

    assert fake_registry_backend.native_calls[0]["serving_container_image_uri"] == (
        "us-docker.pkg.dev/project/repo/sklearn:1.9"
    )
