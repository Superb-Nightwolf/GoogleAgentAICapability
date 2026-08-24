"""Tests for component-first Experiments configuration resolution."""

from mlops.experiments.utils.config_loader import deep_merge, load_config


def test_deep_merge_preserves_and_overrides_nested_values() -> None:
    result = deep_merge({"a": {"x": 1, "y": 2}}, {"a": {"y": 3, "z": 4}})
    assert result == {"a": {"x": 1, "y": 3, "z": 4}}


def test_component_and_model_sections_resolve(tmp_path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
experiments:
  enabled: true
  mandatory:
    vertex_ai: {project_id: '${PROJECT_ID}'}
  optional:
    vertex_ai: {location: us-central1}
    logging_defaults:
      model: {enabled: false, strategy: auto, fallback_to_artifact: false}
    selection_defaults: {enabled: false}
  models:
    first:
      enabled: true
      mandatory: {name: first-name, adapter: adapter_one, framework: sklearn}
      optional: {iterations: 2}
""",
        encoding="utf-8",
    )
    result = load_config(config_path, {"PROJECT_ID": "resolved-project"})
    assert result["vertex_ai"] == {"project_id": "resolved-project", "location": "us-central1"}
    assert result["experiments"]["first"]["iterations"] == 2
    assert result["experiments"]["first"]["name"] == "first-name"
    assert result["experiments"]["first"]["logging"]["model"]["enabled"] is False


def test_ds_friendly_tensorboard_is_disabled_by_default(tmp_path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
experiments:
  enabled: true
  mandatory:
    project_id: project
    staging_bucket: gs://bucket
  optional: {}
  models:
    first:
      enabled: true
      mandatory:
        experiment_name: first-name
        integration: first
        framework: sklearn
        selection_metric: score
      optional: {}
""",
        encoding="utf-8",
    )
    assert load_config(config_path)["experiments"]["first"]["tensorboard_resource"] is False


def test_ds_friendly_tensorboard_requires_explicit_opt_in(tmp_path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
experiments:
  enabled: true
  mandatory:
    project_id: project
    staging_bucket: gs://bucket
  optional:
    use_tensorboard: true
  models:
    first:
      enabled: true
      mandatory:
        experiment_name: first-name
        integration: first
        framework: sklearn
        selection_metric: score
      optional: {}
""",
        encoding="utf-8",
    )
    assert load_config(config_path)["experiments"]["first"]["tensorboard_resource"] is True


def test_experiment_and_run_lifecycle_defaults_remain_independent(tmp_path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
experiments:
  enabled: true
  mandatory:
    vertex_ai: {project_id: project, location: us-central1}
  optional:
    experiment_defaults:
      reuse_if_exists: true
      tensorboard_resource: projects/p/locations/l/tensorboards/experiment
    run_defaults:
      reuse_if_exists: false
      tensorboard_resource: projects/p/locations/l/tensorboards/run
  models:
    first:
      enabled: true
      mandatory: {name: first-name, adapter: adapter_one}
      optional: {}
""",
        encoding="utf-8",
    )
    experiment = load_config(config_path)["experiments"]["first"]
    assert experiment["reuse_if_exists"] is True
    assert experiment["run_reuse_if_exists"] is False
    assert experiment["tensorboard_resource"].endswith("/experiment")
    assert experiment["run_tensorboard_resource"].endswith("/run")
