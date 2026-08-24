"""Tests for disabled logging and failed-run state handling."""

from types import SimpleNamespace

import pytest

from mlops.experiments.config.config import ExperimentRuntime
from mlops.experiments.experiment_run import execute_run


def make_runtime(logging_config) -> ExperimentRuntime:
    config = {"adapter": "test_adapter", "logging": logging_config, "selection": {"enabled": False}}
    return ExperimentRuntime("key", "experiment", "run", "test", "test_adapter", "sklearn", 1, None, {}, config)


def test_disabled_param_metric_and_model_logging(fake_backend) -> None:
    adapter = SimpleNamespace(train_run=lambda prepared, write_outputs: {"params": {"x": 1}, "metrics": {"m": 2.0}})
    outcome = execute_run(
        fake_backend,
        adapter,
        make_runtime({"params": False, "metrics": False, "model": {"enabled": False}, "autolog": {"enabled": False}}),
        write_outputs=False,
    )
    assert outcome.state == "COMPLETE"
    assert fake_backend.params == []
    assert fake_backend.metrics == []


def test_training_failure_marks_run_failed(fake_backend) -> None:
    def fail(prepared, write_outputs):
        raise ValueError("training broke")

    adapter = SimpleNamespace(train_run=fail)
    with pytest.raises(RuntimeError, match="training broke"):
        execute_run(
            fake_backend,
            adapter,
            make_runtime({"model": {"enabled": False}, "autolog": {"enabled": False}}),
            write_outputs=True,
        )
    assert fake_backend.ended[-1] == ("run", "FAILED")


def test_result_artifact_is_associated_with_run(fake_backend) -> None:
    adapter = SimpleNamespace(
        train_run=lambda prepared, write_outputs: {
            "params": {},
            "metrics": {},
            "artifacts": [{"uri": "gs://example-bucket/report.json", "display_name": "report"}],
        }
    )
    outcome = execute_run(
        fake_backend,
        adapter,
        make_runtime({"model": {"enabled": False}, "autolog": {"enabled": False}}),
        write_outputs=False,
    )
    assert outcome.artifact_logging[0]["uri"] == "gs://example-bucket/report.json"


def test_model_lineage_is_persisted_for_registry_handoff(fake_backend, tmp_path) -> None:
    """A later Registry process can recover the exact Experiment artifact."""

    adapter = SimpleNamespace(
        train_run=lambda prepared, write_outputs: {
            "model": {"trained": True},
            "params": {},
            "metrics": {},
            "framework": "custom",
            "framework_version": "1",
        }
    )
    runtime = make_runtime(
        {
            "params": True,
            "metrics": True,
            "model": {"enabled": True, "strategy": "artifact", "serializer": "pickle"},
            "autolog": {"enabled": False},
        }
    )
    runtime.experiment_config["artifacts"] = {"root_uri": str(tmp_path)}
    object.__setattr__(runtime, "artifact_root", str(tmp_path))
    execute_run(fake_backend, adapter, runtime, write_outputs=False)
    lineage = fake_backend.params[-1]
    assert lineage["model.mode"] == "metadata_artifact"
    assert lineage["model.uri"].endswith("model.pkl")
    assert lineage["model.framework"] == "custom"
