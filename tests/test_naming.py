"""Tests for generic run naming and Vertex-safe resource IDs."""

from datetime import datetime, timezone

from mlops.experiments.utils.naming import build_run_name, sanitize_resource_id


def test_resource_name_sanitization() -> None:
    assert sanitize_resource_id("  My Model__V1! ") == "my-model-v1"
    assert sanitize_resource_id("123", prefix_if_digit="model") == "model-123"
    assert sanitize_resource_id("***", fallback="item") == "item"


def test_run_name_uses_configurable_components() -> None:
    config = {
        "name": "fallback",
        "model_family": "regression",
        "run_naming": {"components": ["model_family", "iteration", "entity"], "append_timestamp": True},
    }
    prepared = {"iteration": 2, "entity": "Segment A"}
    name = build_run_name(config, prepared, now=datetime(2026, 8, 21, 1, 2, 3, tzinfo=timezone.utc))
    assert name == "regression-iter-02-segment-a-20260821-010203"

