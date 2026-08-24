"""Model Registry new-model/new-version/default/alias behavior tests."""

import pytest

from mlops.model_registry.utils.identity import derive_model_identity
from mlops.model_registry.utils.model_upload import register_source
from mlops.model_registry.utils.types import ModelSource


def _register(fake_registry_backend, valid_registry_config, source_id="source-v1"):
    workflow = valid_registry_config["registry_models"]["model_a"]
    source = ModelSource("external", source_id, framework="custom", artifact_uri="gs://bucket/model", params={"use_case": "quality"})
    identity = derive_model_identity(workflow["identity"], source)
    return register_source(fake_registry_backend, "model_a", workflow, source, identity, "gs://root")[0]


def test_auto_creates_model_then_new_version(fake_registry_backend, valid_registry_config) -> None:
    first = _register(fake_registry_backend, valid_registry_config)
    second = _register(fake_registry_backend, valid_registry_config, "source-v2")
    assert first.created_new_model is True
    assert second.created_new_model is False
    assert second.parent_model is not None
    assert second.is_default_version is True


def test_version_modes_fail_on_contradictory_existence(fake_registry_backend, valid_registry_config) -> None:
    workflow = valid_registry_config["registry_models"]["model_a"]
    workflow["versioning"]["mode"] = "new_version"
    with pytest.raises(RuntimeError, match="does not exist"):
        _register(fake_registry_backend, valid_registry_config)
    workflow["versioning"]["mode"] = "auto"
    _register(fake_registry_backend, valid_registry_config)
    workflow["versioning"]["mode"] = "new_model"
    with pytest.raises(RuntimeError, match="already exists"):
        _register(fake_registry_backend, valid_registry_config, "source-v2")


def test_default_false_and_explicit_alias_are_passed(fake_registry_backend, valid_registry_config) -> None:
    versioning = valid_registry_config["registry_models"]["model_a"]["versioning"]
    versioning["is_default_version"] = False
    result = _register(fake_registry_backend, valid_registry_config)
    assert result.is_default_version is False
    assert "candidate" in result.version_aliases
