"""Model retrieval, versions/aliases, listing, and normalized properties tests."""

from mlops.model_registry.utils.model_queries import list_registered_models, retrieve_model


def test_retrieve_by_alias_and_list(fake_registry_backend) -> None:
    model = fake_registry_backend._commit({"model_id": "validation-model", "version_aliases": ["candidate"]})
    _, properties = retrieve_model(fake_registry_backend, "validation-model", "candidate")
    assert properties["version_id"] == model.version_id
    listed = list_registered_models(fake_registry_backend, {"filter": None, "order_by": "create_time desc"})
    assert listed[0]["resource_name"].endswith("/validation-model")
