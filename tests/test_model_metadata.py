"""Config-driven metadata update test."""

from mlops.model_registry.utils.model_queries import update_model_metadata


def test_metadata_update_returns_current_properties(fake_registry_backend) -> None:
    model = fake_registry_backend._commit({"model_id": "validation-model"})
    _, properties = update_model_metadata(fake_registry_backend, model, {"display_name": "New", "description": "Description", "labels": {"env": "test"}})
    assert properties["display_name"] == "New"
    assert properties["labels"] == {"env": "test"}
