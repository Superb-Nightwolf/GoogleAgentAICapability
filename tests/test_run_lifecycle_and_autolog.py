"""Tests for package-level run lifecycle and autologging functions."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

from mlops.experiments.experiment_autolog import (
    disable_experiment_autologging,
    enable_experiment_autologging,
)
from mlops.experiments.vertex_experiment_run import (
    end_experiment_run,
    start_experiment_run,
)


def _install_fake_aiplatform(monkeypatch, fake_aiplatform):
    """Install a minimal fake ``google.cloud.aiplatform`` module tree."""
    google_module = ModuleType("google")
    cloud_module = ModuleType("google.cloud")
    cloud_module.aiplatform = fake_aiplatform
    google_module.cloud = cloud_module
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.cloud", cloud_module)
    monkeypatch.setitem(
        sys.modules, "google.cloud.aiplatform", fake_aiplatform
    )


def test_start_run_resumes_explicitly_created_run(monkeypatch):
    """The lifecycle function should attach the created run with resume=True."""
    calls = []
    current_run = SimpleNamespace(
        name="run-1", resource_name="projects/p/runs/run-1"
    )
    fake = ModuleType("google.cloud.aiplatform")

    def fake_start_run(*, run, tensorboard, resume):
        """Record the start-run arguments and return the active run."""
        calls.append((run, tensorboard, resume))
        return current_run

    fake.start_run = fake_start_run
    _install_fake_aiplatform(monkeypatch, fake)

    config = {"run": {"name": "fallback", "tensorboard_resource": "tb-1"}}
    created_run = SimpleNamespace(name="run-1")
    result = start_experiment_run(config, created_run)

    assert result is current_run
    assert calls == [("run-1", "tb-1", True)]


def test_autolog_enable_and_disable(monkeypatch):
    """Autologging should call the SDK once to enable and once to disable."""
    calls = []
    fake = ModuleType("google.cloud.aiplatform")

    def fake_autolog(disable=False):
        """Record whether the SDK was asked to enable or disable autologging."""
        calls.append(disable)

    fake.autolog = fake_autolog
    _install_fake_aiplatform(monkeypatch, fake)
    config = {
        "logging": {
            "autolog": {"enabled": True, "disable_after_training": True}
        }
    }

    assert enable_experiment_autologging(config) is True
    assert disable_experiment_autologging(config, active=True) is True
    assert calls == [False, True]


def test_autolog_disabled_is_no_op(monkeypatch):
    """A disabled configuration should not import or call the cloud SDK."""
    config = {
        "logging": {
            "autolog": {"enabled": False, "disable_after_training": True}
        }
    }
    assert enable_experiment_autologging(config) is False


def test_end_run_uses_package_level_api(monkeypatch):
    """The lifecycle function should end the SDK's current experiment run."""
    end_calls = []
    fake_aiplatform = ModuleType("google.cloud.aiplatform")

    def fake_end_run(*, state):
        """Record the terminal state supplied to the package-level API."""
        end_calls.append(state)

    fake_aiplatform.end_run = fake_end_run
    _install_fake_aiplatform(monkeypatch, fake_aiplatform)

    aiplatform_v1_module = ModuleType("google.cloud.aiplatform_v1")
    types_module = ModuleType("google.cloud.aiplatform_v1.types")
    types_module.Execution = SimpleNamespace(
        State=SimpleNamespace(COMPLETE="COMPLETE", FAILED="FAILED")
    )
    aiplatform_v1_module.types = types_module
    monkeypatch.setitem(
        sys.modules, "google.cloud.aiplatform_v1", aiplatform_v1_module
    )
    monkeypatch.setitem(
        sys.modules, "google.cloud.aiplatform_v1.types", types_module
    )

    end_experiment_run(SimpleNamespace(name="run-1"), "COMPLETE")
    assert end_calls == ["COMPLETE"]
