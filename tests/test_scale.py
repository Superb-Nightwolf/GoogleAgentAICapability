"""Scale-oriented suite test for many experiments and prepared candidates."""

from __future__ import annotations

import yaml

from mlops.experiments.experiment_driver import execute_experiments


def test_many_models_create_many_experiments_and_runs(tmp_path, fake_backend) -> None:
    """Twenty configured models with five candidates each create 100 runs."""

    model_config = tmp_path / "model.yaml"
    model_config.write_text(
        yaml.safe_dump(
            {
                "data_science_model": {
                    "enabled": True,
                    "mandatory": {"base_quality": 100, "candidate_values": [1, 2, 3, 4, 5]},
                    "optional": {},
                }
            }
        ),
        encoding="utf-8",
    )
    catalog = tmp_path / "adapter-catalog.yaml"
    catalog.write_text(
        yaml.safe_dump(
            {
                "experiment_adapters": {
                    "enabled": True,
                    "mandatory": {"version": 1},
                    "optional": {
                        "defaults": {
                            "enabled": True,
                            "safeguards": {"max_runs_per_experiment": 1000},
                            "training": {
                                "arguments": {
                                    "candidate": "$prepared.candidate",
                                    "model_config": "$prepared.model_config",
                                    "write_outputs": "$write_outputs",
                                }
                            },
                            "result_mapping": {
                                "params": {"source": "native_params", "required": True},
                                "metrics": {"source": "native_metrics", "required": True},
                                "framework": {"source": "native_framework", "default": None},
                                "metadata": {"source": "native_metadata", "default": {}},
                            },
                            "logging": {"include_candidate_params": True, "static_params": {}},
                        }
                    },
                    "integrations": {
                        "generic_model": {
                            "enabled": True,
                            "mandatory": {
                                "model_config_path": str(model_config),
                                "framework": "test-framework",
                                "training": {
                                    "callable": "tests.fixtures.generic_model:train_candidate"
                                },
                            },
                            "optional": {
                                "flavor": "test-flavor",
                                "model_family": "regression",
                                "preparation": {
                                    "strategy": "grid",
                                    "iterations_mode": "strict",
                                    "parameters": {"value": {"source": "candidate_values"}},
                                },
                            },
                        },
                    }
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    experiments = {}
    for index in range(20):
        experiments[f"model_{index:02d}"] = {
            "enabled": True,
            "mandatory": {
                "name": f"logical-model-{index:02d}",
                "adapter": "generic_adapter",
                "framework": "test-framework",
                "adapter_config": {
                    "catalog_path": str(catalog),
                    "integration_key": "generic_model",
                },
            },
            "optional": {
                "iterations": 5,
                "run_naming": {"components": ["iteration", "value"], "append_timestamp": False},
                "logging": {
                    "params": True,
                    "metrics": True,
                    "model": {
                        "enabled": False,
                        "strategy": "auto",
                        "fallback_to_artifact": False,
                    },
                },
                "selection": {"enabled": False},
            },
        }
    suite_config = tmp_path / "experiments.yaml"
    suite_config.write_text(
        yaml.safe_dump(
            {
                "experiments": {
                    "enabled": True,
                    "mandatory": {
                        "vertex_ai": {"project_id": "test-project", "location": "us-central1"},
                        "execution": {"environment": "scale-test"},
                    },
                    "optional": {},
                    "models": experiments,
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    outcome = execute_experiments(suite_config, backend=fake_backend)
    assert outcome.state == "COMPLETE"
    assert len(outcome.experiments) == 20
    assert len(fake_backend.experiments) == 20
    assert len(fake_backend.started) == 100
    assert all(len(experiment.runs) == 5 for experiment in outcome.experiments)
