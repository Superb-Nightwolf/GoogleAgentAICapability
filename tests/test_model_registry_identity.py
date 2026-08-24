"""Arbitrary config-driven identity and transform tests."""

from mlops.model_registry.utils.identity import derive_model_identity
from mlops.model_registry.utils.types import ModelSource


def test_identity_uses_arbitrary_fields_and_templates() -> None:
    source = ModelSource("external", "v1", params={"region_code": " WEST "})
    config = {
        "fields": {
            "area": {
                "parameter_keys": ["region_code"],
                "transforms": [{"type": "strip"}, {"type": "lowercase"}],
            },
            "kind": {"fallback": "Demand"},
        },
        "model_id_template": "{kind}-{area}",
        "display_name_template": "{kind} | {area}",
    }
    identity = derive_model_identity(config, source)
    assert identity.model_id == "demand-west"
    assert identity.display_name == "Demand | west"
