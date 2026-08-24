"""Disabled and enabled high-level model copy tests."""

from mlops.model_registry.utils.model_copy import copy_if_enabled


def test_copy_is_opt_in(fake_registry_backend) -> None:
    model = fake_registry_backend._commit({"model_id": "validation-model"})
    assert copy_if_enabled(fake_registry_backend, model, {"enabled": False}) is None
    copied = copy_if_enabled(fake_registry_backend, model, {"enabled": True, "destination_location": "europe-west1", "destination_model_id": "copy"})
    assert copied["resource_name"].endswith("/copy")
