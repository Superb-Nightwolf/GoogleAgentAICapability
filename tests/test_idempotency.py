"""Deterministic source alias and duplicate registration tests."""

from mlops.model_registry.utils.identity import derive_model_identity
from mlops.model_registry.utils.model_upload import register_source, source_alias
from mlops.model_registry.utils.types import ModelSource


def test_source_alias_is_stable_and_duplicate_skips(fake_registry_backend, valid_registry_config) -> None:
    workflow = valid_registry_config["registry_models"]["model_a"]
    source = ModelSource("external", "same-source", framework="custom", artifact_uri="gs://b/m", params={"use_case": "quality"})
    identity = derive_model_identity(workflow["identity"], source)
    first, _ = register_source(fake_registry_backend, "model_a", workflow, source, identity, "gs://root")
    second, _ = register_source(fake_registry_backend, "model_a", workflow, source, identity, "gs://root")
    assert first.status == "REGISTERED"
    assert second.status == "SKIPPED_ALREADY_REGISTERED"
    assert source_alias("same-source") in first.version_aliases
    assert len(fake_registry_backend.models[identity.model_id]) == 1
