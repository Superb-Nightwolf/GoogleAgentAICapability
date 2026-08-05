"""Main config-driven entry point for Vertex AI Experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from mlops.experiments.config import load_config
from mlops.experiments.experiment_autolog import (
    disable_experiment_autologging,
    enable_experiment_autologging,
    should_disable_autologging_after_training,
)
from mlops.experiments.experiment_comparison import select_champion_run
from mlops.experiments.utils.logger import configure_logging, get_logger
from mlops.experiments.utils.training_loader import execute_training
from mlops.experiments.vertex_experiment import get_or_create_experiment
from mlops.experiments.vertex_experiment_run import (
    create_experiment_run,
    end_experiment_run,
    start_experiment_run,
    log_training_result,
)

_LOGGER = get_logger(__name__)


def execute_experiment(config_path: str | Path) -> Dict[str, Any]:
    """Execute one complete config-driven Vertex AI experiment workflow.

    The function initializes Vertex AI, gets or creates the parent experiment,
    creates or retrieves an experiment run, executes the configured training
    function, logs all enabled outputs, closes the run, and optionally compares
    all completed runs to select a champion.

    Args:
        config_path: Path to the experiment YAML configuration.

    Returns:
        A summary dictionary containing experiment/run resource names, logged
        values, and optional champion-selection output.

    Raises:
        Exception: Re-raises configuration, training, Vertex API, storage,
            model-serialization, or configured champion-selection failures.
    """
    from google.cloud import aiplatform

    config = load_config(config_path)
    configure_logging(config)
    vertex_cfg = config["vertex_ai"]

    _LOGGER.info(
        "event=experiment_execution_started config_path=%s project=%s location=%s",
        Path(config_path).expanduser(),
        vertex_cfg["project_id"],
        vertex_cfg["location"],
    )

    experiment_cfg = config["experiment"]
    tensorboard_setting = experiment_cfg.get("tensorboard_resource")
    if (
        tensorboard_setting is None
        and not config["logging"]["autolog"]["enabled"]
        and not config["logging"]["time_series"]["enabled"]
    ):
        # Prevent the SDK from implicitly creating/assigning a default
        # TensorBoard when neither autologging nor time-series logging needs it.
        tensorboard_setting = False

    aiplatform.init(
        project=vertex_cfg["project_id"],
        location=vertex_cfg["location"],
        staging_bucket=vertex_cfg["staging_bucket"],
        experiment=experiment_cfg["name"],
        experiment_description=experiment_cfg.get("description"),
        experiment_tensorboard=tensorboard_setting,
    )
    _LOGGER.info("event=vertex_ai_initialized")

    experiment = get_or_create_experiment(config)
    created_run = create_experiment_run(config, experiment)
    run = start_experiment_run(config, created_run)
    autolog_active = False
    autolog_disabled = False

    try:
        autolog_active = enable_experiment_autologging(config)
        try:
            training_result = execute_training(config["training"])
        finally:
            if (
                autolog_active
                and should_disable_autologging_after_training(config)
            ):
                disable_experiment_autologging(config, active=True)
                autolog_disabled = True

        logged = log_training_result(config, run, training_result)
        logged["autolog"] = {
            "enabled": autolog_active,
            "disabled_after_training": autolog_disabled,
        }
        end_experiment_run(run, "COMPLETE")
        if autolog_active and not autolog_disabled:
            disable_experiment_autologging(config, active=True)
            autolog_disabled = True
            logged["autolog"]["disabled_after_run"] = True
        _LOGGER.info(
            "event=experiment_execution_completed experiment=%s run=%s",
            experiment.name,
            run.name,
        )
    except Exception:
        if autolog_active and not autolog_disabled:
            try:
                disable_experiment_autologging(config, active=True)
                autolog_disabled = True
            except Exception:
                _LOGGER.exception(
                    "event=experiment_autologging_cleanup_failed run=%s",
                    getattr(run, "name", "unknown"),
                )
        _LOGGER.exception(
            "event=experiment_execution_failed experiment=%s run=%s",
            getattr(experiment, "name", "unknown"),
            getattr(run, "name", "unknown"),
        )
        try:
            end_experiment_run(run, "FAILED")
        except Exception:
            _LOGGER.exception(
                "event=experiment_run_failure_state_update_failed run=%s",
                getattr(run, "name", "unknown"),
            )
        raise

    selection: Dict[str, Any] = {"enabled": False}
    if config["selection"]["enabled"]:
        try:
            selection = select_champion_run(config, experiment)
        except Exception as exc:
            _LOGGER.exception(
                "event=champion_selection_failed experiment=%s run=%s",
                experiment.name,
                run.name,
            )
            if config["selection"]["fail_on_error"]:
                raise
            selection = {
                "enabled": True,
                "status": "failed",
                "error": str(exc),
            }

    return {
        "experiment_name": experiment.name,
        "experiment_resource_name": experiment.resource_name,
        "run_name": run.name,
        "run_resource_name": run.resource_name,
        "logged": logged,
        "selection": selection,
    }


def main() -> None:
    """Parse command-line arguments and execute the configured experiment."""
    parser = argparse.ArgumentParser(
        description="Run a config-driven Vertex AI experiment."
    )
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()
    result = execute_experiment(args.config)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
