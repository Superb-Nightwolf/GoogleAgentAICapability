"""Registry suite orchestration and continuation tests."""

from copy import deepcopy

from mlops.model_registry.model_registry_run import _execute_resolved_config


def test_suite_registers_multiple_workflows(fake_registry_backend, valid_registry_config) -> None:
    second = deepcopy(valid_registry_config["registry_models"]["model_a"])
    second["source"]["source_id"] = "source-b"
    second["source"]["params"]["use_case"] = "second"
    valid_registry_config["registry_models"]["model_b"] = second
    result = _execute_resolved_config(valid_registry_config, fake_registry_backend)
    assert result["state"] == "COMPLETE"
    assert set(result["workflows"]) == {"model_a", "model_b"}


def test_continue_on_workflow_failure_records_partial(fake_registry_backend, valid_registry_config) -> None:
    valid_registry_config["execution"]["continue_on_workflow_failure"] = True
    valid_registry_config["registry_models"]["model_a"]["unsupported_frameworks"]["default"]["serving_container_image_uri"] = None
    result = _execute_resolved_config(valid_registry_config, fake_registry_backend)
    assert result["state"] == "PARTIAL_FAILURE"
    assert result["workflows"]["model_a"][0]["status"] == "FAILED"


def test_disabled_capability_does_not_initialize_vertex(fake_registry_backend, valid_registry_config) -> None:
    """The master Registry switch performs a successful no-op."""

    valid_registry_config["enabled"] = False
    result = _execute_resolved_config(valid_registry_config, fake_registry_backend)
    assert result["state"] == "COMPLETE"
    assert fake_registry_backend.initialized is None
