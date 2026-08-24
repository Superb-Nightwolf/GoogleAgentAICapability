"""End-to-end API tests using a fake Vertex backend and adapter."""

from types import SimpleNamespace

import pytest

from mlops.experiments import experiment_driver
from src.experiment_adapters.config import AdapterCatalogError


def test_disabled_experiments_does_not_initialize_vertex(monkeypatch, tmp_path, fake_backend) -> None:
    """The master Experiments switch performs a successful no-op."""

    config = tmp_path / "config.yaml"
    config.write_text(
        """
experiments:
  enabled: false
  mandatory:
    vertex_ai: {project_id: test-project, location: us-central1}
  optional: {}
  models:
    model:
      enabled: true
      mandatory: {name: model, adapter: test_adapter}
      optional: {logging: {model: {enabled: false}}, selection: {enabled: false}}
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(experiment_driver, "load_adapter", lambda name: None)
    outcome = experiment_driver.execute_experiments(config, backend=fake_backend)
    assert outcome.state == "COMPLETE"
    assert fake_backend.initialized is None


def test_multiple_experiments_execute(monkeypatch, tmp_path, fake_backend) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        """
experiments:
  enabled: true
  mandatory:
    vertex_ai: {project_id: test-project, location: us-central1}
    execution: {environment: test}
  optional:
    execution: {continue_on_experiment_failure: false}
  models:
    first:
      enabled: true
      mandatory: {name: first, adapter: test_adapter, framework: sklearn}
      optional:
        run_naming: {components: [iteration], append_timestamp: false}
        logging: {model: {enabled: false, strategy: auto, fallback_to_artifact: false}}
        selection: {enabled: false}
    second:
      enabled: true
      mandatory: {name: second, adapter: test_adapter, framework: sklearn}
      optional:
        run_naming: {components: [iteration], append_timestamp: false}
        logging: {model: {enabled: false, strategy: auto, fallback_to_artifact: false}}
        selection: {enabled: false}
""",
        encoding="utf-8",
    )
    adapter = SimpleNamespace(
        prepare_runs=lambda **kwargs: [{"iteration": 1}],
        train_run=lambda prepared, write_outputs: {"params": {}, "metrics": {"score": 1.0}, "framework": "sklearn"},
    )
    monkeypatch.setattr(experiment_driver, "load_adapter", lambda name: adapter)
    outcome = experiment_driver.execute_experiments(config, backend=fake_backend)
    assert outcome.state == "COMPLETE"
    assert [item.experiment_key for item in outcome.experiments] == ["first", "second"]
    assert len(fake_backend.started) == 2


def test_continue_on_run_failure_records_partial_outcome(monkeypatch, tmp_path, fake_backend) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        """
experiments:
  enabled: true
  mandatory:
    vertex_ai: {project_id: test-project, location: us-central1}
    execution: {environment: test}
  optional:
    execution: {continue_on_run_failure: true}
  models:
    model:
      enabled: true
      mandatory: {name: model, adapter: test_adapter, framework: sklearn}
      optional:
        run_naming: {components: [iteration], append_timestamp: false}
        logging: {model: {enabled: false, strategy: auto, fallback_to_artifact: false}}
        selection: {enabled: false}
""",
        encoding="utf-8",
    )
    calls = {"count": 0}

    def train(prepared, write_outputs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise ValueError("first candidate failed")
        return {"params": {}, "metrics": {"score": 1.0}, "framework": "sklearn"}

    adapter = SimpleNamespace(
        prepare_runs=lambda **kwargs: [{"iteration": 1}, {"iteration": 2}],
        train_run=train,
    )
    monkeypatch.setattr(experiment_driver, "load_adapter", lambda name: adapter)
    outcome = experiment_driver.execute_experiments(config, backend=fake_backend)
    assert outcome.state == "PARTIAL_FAILURE"
    assert [run.state for run in outcome.experiments[0].runs] == ["FAILED", "COMPLETE"]


def test_total_run_safeguard_stops_oversized_plan(monkeypatch, tmp_path, fake_backend) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        """
experiments:
  enabled: true
  mandatory:
    vertex_ai: {project_id: test-project, location: us-central1}
    execution: {environment: test}
  optional:
    execution: {max_total_runs: 1}
  models:
    model:
      enabled: true
      mandatory: {name: model, adapter: test_adapter, framework: sklearn}
      optional:
        logging: {model: {enabled: false, strategy: auto, fallback_to_artifact: false}}
        selection: {enabled: false}
""",
        encoding="utf-8",
    )
    adapter = SimpleNamespace(
        prepare_runs=lambda **kwargs: [{"iteration": 1}, {"iteration": 2}],
        train_run=lambda prepared, write_outputs: {"params": {}, "metrics": {}},
    )
    monkeypatch.setattr(experiment_driver, "load_adapter", lambda name: adapter)
    with pytest.raises(RuntimeError, match="max_total_runs=1"):
        experiment_driver.execute_experiments(config, backend=fake_backend)


def test_adapter_catalog_preflight_happens_before_vertex_initialization(tmp_path, fake_backend) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        """
experiments:
  enabled: true
  mandatory:
    vertex_ai: {project_id: test-project, location: us-central1}
  optional: {}
  models:
    model:
      enabled: true
      mandatory:
        name: model
        adapter: generic_adapter
        framework: sklearn
        adapter_config:
          catalog_path: src/experiment_adapters/config.yaml
          integration_key: missing-integration
      optional:
        logging: {model: {enabled: false, strategy: auto, fallback_to_artifact: false}}
        selection: {enabled: false}
""",
        encoding="utf-8",
    )
    with pytest.raises(AdapterCatalogError, match="unknown adapter integration"):
        experiment_driver.execute_experiments(config, backend=fake_backend)
    assert fake_backend.initialized is None
