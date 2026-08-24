"""Large Experiment discovery, fan-out, version grouping, and safeguards."""

from copy import deepcopy

import pytest

from mlops.model_registry.model_registry_run import _execute_resolved_config
from mlops.model_registry.utils.experiment_discovery import discover_experiment_names


def _discovery_config(valid_registry_config, names):
    """Build a resolved discovery-only suite from the shared Registry fixture."""

    template = deepcopy(valid_registry_config["registry_models"]["model_a"])
    template["source"] = {
        "type": "experiment",
        "experiment_name": "__discovered__",
        "selection": {"mode": "completed_runs"},
    }
    template["identity"] = {
        "fields": {
            "experiment": {
                "parameter_keys": ["experiment.name"],
                "transforms": [{"type": "sanitize"}],
            }
        },
        "model_id_template": "{experiment}",
        "display_name_template": "{experiment}",
    }
    template["supported_frameworks"] = {"sklearn": {"enabled": True}}
    valid_registry_config["registry_models"] = {}
    valid_registry_config["experiment_discovery"] = {
        "enabled": True,
        "config": {
            "mode": "names",
            "names": list(names),
            "include_name_regex": None,
            "exclude_name_regex": None,
            "exclude_configured": True,
            "allow_empty": False,
        },
        "template": template,
    }
    valid_registry_config["execution"]["safeguards"] = {
        "max_experiments": 10000,
        "max_runs_per_experiment": 1000,
        "max_total_registrations": 100000,
        "batch_size": 100,
    }
    valid_registry_config["execution"]["retry"] = {
        "max_attempts": 1,
        "initial_delay_seconds": 0,
        "multiplier": 1,
        "max_delay_seconds": 0,
    }
    return valid_registry_config


def test_discovery_accepts_ten_thousand_configured_names(fake_registry_backend) -> None:
    """The supported project-scale ceiling resolves deterministically in YAML order."""

    names = [f"experiment-{index:05d}" for index in reversed(range(10000))]
    discovery = {
        "enabled": True,
        "config": {
            "mode": "names",
            "names": names,
            "include_name_regex": r"^experiment-",
            "exclude_name_regex": None,
            "exclude_configured": True,
            "allow_empty": False,
        },
    }
    resolved = discover_experiment_names(fake_registry_backend, discovery, set())
    assert len(resolved) == 10000
    assert resolved[0] == "experiment-00000"
    assert resolved[-1] == "experiment-09999"


def test_discovered_experiments_create_one_model_with_versions_per_run(
    fake_registry_backend, valid_registry_config
) -> None:
    """Each Experiment becomes one model and its selected runs become versions."""

    config = _discovery_config(valid_registry_config, ["exp-a", "exp-b"])
    native_model = type("NativeModel", (), {"artifact_id": "native"})()
    for experiment_name in ("exp-a", "exp-b"):
        fake_registry_backend.rows[experiment_name] = [
            {
                "run_name": f"run-{index}",
                "state": "COMPLETE",
                "params": {"model.framework": "sklearn"},
                "experiment_models": [native_model],
            }
            for index in range(10)
        ]
    result = _execute_resolved_config(config, fake_registry_backend)
    assert result["state"] == "COMPLETE"
    assert len(result["workflows"]["discovered::exp-a"]) == 10
    assert len(result["workflows"]["discovered::exp-b"]) == 10
    assert len(fake_registry_backend.models["exp-a"]) == 10
    assert len(fake_registry_backend.models["exp-b"]) == 10


def test_total_registration_safeguard_stops_fanout(
    fake_registry_backend, valid_registry_config
) -> None:
    """An unsafe Cartesian-scale result stops before the overflowing workflow."""

    config = _discovery_config(valid_registry_config, ["exp-a"])
    config["execution"]["safeguards"]["max_total_registrations"] = 2
    fake_registry_backend.rows["exp-a"] = [
        {
            "run_name": f"run-{index}",
            "state": "COMPLETE",
            "params": {"model.framework": "sklearn"},
            "experiment_models": [type("NativeModel", (), {"artifact_id": "native"})()],
        }
        for index in range(3)
    ]
    with pytest.raises(RuntimeError, match="max_total_registrations"):
        _execute_resolved_config(config, fake_registry_backend)
