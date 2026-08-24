"""Existing model evaluation retrieval, including zero-result success."""

from mlops.model_registry.utils.model_evaluations import retrieve_evaluations


def test_zero_and_specific_evaluations(fake_registry_backend) -> None:
    model = fake_registry_backend._commit({"model_id": "validation-model"})
    assert retrieve_evaluations(fake_registry_backend, model, None) == []
    model.evaluations = [{"id": "e1", "metrics": {"score": 1}}]
    assert retrieve_evaluations(fake_registry_backend, model, "e1")[0]["id"] == "e1"
