"""Every shipped YAML exposes the same component-first public hierarchy."""

from pathlib import Path

import yaml


def test_all_shipped_configs_use_component_first_hierarchy() -> None:
    """Reject retired top-level split blocks and missing component switches."""

    expected = {
        Path("mlops/experiments/config/config.yaml"): "experiments",
        Path("mlops/model_registry/config/config.yaml"): "model_registry",
        Path("src/experiment_adapters/config.yaml"): "experiment_adapters",
        Path("src/data_science_models/sklearn_regression/config.yaml"): "data_science_model",
        Path("src/data_science_models/lightgbm_regression/config.yaml"): "data_science_model",
    }
    for path, root_key in expected.items():
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert set(raw) == {root_key}, path
        component = raw[root_key]
        assert isinstance(component["enabled"], bool), path
        assert isinstance(component["mandatory"], dict), path
        assert isinstance(component["optional"], dict), path
        assert "required" not in raw, path


def test_shipped_capability_configs_hide_platform_internal_blocks() -> None:
    """DS-facing YAML contains friendly controls rather than SDK workflow shape."""

    experiments = yaml.safe_load(
        Path("mlops/experiments/config/config.yaml").read_text(encoding="utf-8")
    )["experiments"]
    assert set(experiments["mandatory"]) == {"project_id", "staging_bucket"}
    assert "vertex_ai" not in experiments["mandatory"]
    assert {
        "experiment_name",
        "integration",
        "framework",
        "selection_metric",
    } <= set(experiments["models"]["sklearn_model"]["mandatory"])

    registry = yaml.safe_load(
        Path("mlops/model_registry/config/config.yaml").read_text(encoding="utf-8")
    )["model_registry"]
    assert set(registry["mandatory"]) == {"project_id", "staging_bucket"}
    assert "registry_defaults" not in registry["optional"]
    experiment_approach = registry["approaches"]["model_from_experiments"]
    assert "discovery_mode" in experiment_approach["optional"]
    assert "register_runs" in experiment_approach["optional"]

    adapters = yaml.safe_load(
        Path("src/experiment_adapters/config.yaml").read_text(encoding="utf-8")
    )["experiment_adapters"]
    assert set(adapters["optional"]) == {"max_runs_per_experiment"}
    assert "training_function" in adapters["integrations"]["sklearn_regression"]["mandatory"]
