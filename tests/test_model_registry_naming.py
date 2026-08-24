"""Registry resource, alias, and label naming tests."""

from mlops.model_registry.utils.naming import sanitize_alias, sanitize_labels, sanitize_model_id


def test_registry_names_are_vertex_safe() -> None:
    assert sanitize_model_id("123 / Validation MODEL") == "model-123-validation-model"
    assert sanitize_alias("1 bad alias") == "a-1-bad-alias"
    assert sanitize_labels({"1 Bad Key": "Some Value"}) == {"k-1-bad-key": "some-value"}
