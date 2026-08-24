"""CLI and Python API for the generic Vertex AI experiment suite."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from mlops.experiments.config.config import (
    DEFAULT_CONFIG_PATH,
    ExperimentOutcome,
    RunOutcome,
    SuiteOutcome,
)
from mlops.experiments.experiment_run import build_runtime, execute_run
from mlops.experiments.utils.adapter_loader import load_adapter
from mlops.experiments.utils.config_loader import load_config
from mlops.experiments.utils.config_validator import select_experiment_keys, validate_config
from mlops.experiments.utils.experiment_comparison import select_champion
from mlops.experiments.utils.logger import configure_logging, event
from mlops.experiments.utils.naming import sanitize_resource_id
from mlops.experiments.utils.vertex_experiment import ExperimentBackend, VertexAIBackend

LOGGER = logging.getLogger(__name__)


def execute_experiments(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    only: list[str] | None = None,
    write_outputs: bool | None = None,
    *,
    select_only: bool = False,
    backend: ExperimentBackend | None = None,
    environment_values: dict[str, str] | None = None,
) -> SuiteOutcome:
    """Execute enabled experiment definitions and return a structured summary.

    Args:
        config_path: YAML path containing component-first configuration.
        only: Optional list of experiment keys; unknown keys are rejected.
        write_outputs: Override for adapter-owned production outputs. ``None``
            uses ``execution.write_production_outputs`` from configuration.
        select_only: Skip preparation/training and run selection on existing runs.
        backend: Optional service implementation, mainly for tests and embedding.
        environment_values: Optional environment mapping used during substitution.

    Returns:
        ``SuiteOutcome`` with per-experiment and per-run terminal states.

    Raises:
        ConfigurationError: For invalid configuration or experiment selection.
        RuntimeError: When failure policy requires stopping the suite.
    """

    config = load_config(config_path, environment_values)
    validate_config(config)
    configure_logging(config.get("application_logging"))
    if not config.get("enabled", True):
        event(LOGGER, "experiments_capability_disabled")
        return SuiteOutcome(state="COMPLETE")
    keys = select_experiment_keys(config, only)
    adapters: dict[str, Any] = {}
    if not select_only:
        for key in keys:
            adapter = load_adapter(config["experiments"][key]["adapter"])
            validate_adapter = getattr(adapter, "validate_adapter_config", None)
            if callable(validate_adapter):
                validate_adapter(config["experiments"][key])
            adapters[key] = adapter
    service = backend or VertexAIBackend()
    service.initialize(config["vertex_ai"])
    execution = config.get("execution", {})
    environment = str(execution.get("environment", "dev"))
    run_id = execution.get("run_id")
    should_write = execution.get("write_production_outputs", True) if write_outputs is None else write_outputs
    continue_on_failure = bool(execution.get("continue_on_experiment_failure", False))
    continue_on_run_failure = bool(execution.get("continue_on_run_failure", False))
    max_experiments = int(execution.get("max_experiments", 1000))
    max_total_runs = int(execution.get("max_total_runs", 100000))
    if len(keys) > max_experiments:
        raise RuntimeError(
            f"selected experiment count {len(keys)} exceeds execution.max_experiments={max_experiments}"
        )
    planned_run_count = 0
    outcomes: list[ExperimentOutcome] = []
    for key in keys:
        definition = config["experiments"][key]
        experiment_name = sanitize_resource_id(definition["name"])
        outcome = ExperimentOutcome(key, experiment_name, "RUNNING")
        outcomes.append(outcome)
        try:
            event(LOGGER, "experiment_prepare_started", experiment_key=key, experiment_name=experiment_name)
            service.get_or_create_experiment(experiment_name, definition)
            event(LOGGER, "experiment_created", experiment_key=key, experiment_name=experiment_name)
            had_run_failures = False
            if not select_only:
                adapter = adapters[key]
                prepared_runs = adapter.prepare_runs(
                    environment=environment,
                    experiment_config=definition,
                    run_id=run_id,
                )
                if not isinstance(prepared_runs, list):
                    raise ValueError("adapter prepare_runs must return a list")
                planned_run_count += len(prepared_runs)
                if planned_run_count > max_total_runs:
                    raise RuntimeError(
                        f"planned run count {planned_run_count} exceeds "
                        f"execution.max_total_runs={max_total_runs}"
                    )
                seen_run_names: set[str] = set()
                for prepared in prepared_runs:
                    runtime = build_runtime(
                        experiment_key=key,
                        experiment_config=definition,
                        prepared=prepared,
                        environment=environment,
                        run_id=run_id,
                    )
                    if runtime.run_name in seen_run_names:
                        raise ValueError(
                            f"adapter prepared duplicate run name '{runtime.run_name}'; "
                            "add a distinguishing run_naming component"
                        )
                    seen_run_names.add(runtime.run_name)
                    try:
                        outcome.runs.append(
                            execute_run(
                                service,
                                adapter,
                                runtime,
                                write_outputs=bool(should_write),
                            )
                        )
                    except Exception as run_error:
                        had_run_failures = True
                        outcome.runs.append(
                            RunOutcome(
                                run_name=runtime.run_name,
                                state="FAILED",
                                error=str(run_error),
                            )
                        )
                        LOGGER.exception(
                            "event=experiment_run_failed experiment_key=%r run_name=%r",
                            key,
                            runtime.run_name,
                        )
                        if not definition.get(
                            "continue_on_run_failure",
                            continue_on_run_failure,
                        ):
                            raise
            try:
                outcome.selection = select_champion(service, experiment_name, definition)
            except Exception:
                LOGGER.exception("event=selection_failed experiment_key=%r", key)
                if definition.get("selection", {}).get("fail_on_error", False):
                    raise
                outcome.selection = []
            if outcome.selection:
                event(LOGGER, "champion_selected", experiment_key=key, run_name=outcome.selection[0]["run_name"])
            outcome.state = "PARTIAL_FAILURE" if had_run_failures else "COMPLETE"
        except Exception as exc:
            outcome.state = "FAILED"
            outcome.error = str(exc)
            LOGGER.exception("event=experiment_failed experiment_key=%r", key)
            if not continue_on_failure:
                raise RuntimeError(f"experiment '{key}' failed: {exc}") from exc
    suite_state = "COMPLETE" if all(item.state == "COMPLETE" for item in outcomes) else "PARTIAL_FAILURE"
    return SuiteOutcome(state=suite_state, experiments=outcomes)


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser used by ``python -m``."""

    parser = argparse.ArgumentParser(description="Run configured Vertex AI experiments")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="YAML configuration path")
    parser.add_argument("--only", nargs="+", help="Run only these configured experiment keys")
    parser.add_argument("--no-write", action="store_true", help="Pass write_outputs=False to adapters")
    parser.add_argument("--select-only", action="store_true", help="Skip training and select from existing runs")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute the CLI and return a conventional process exit code."""

    args = build_parser().parse_args(argv)
    outcome = execute_experiments(
        config_path=args.config,
        only=args.only,
        write_outputs=False if args.no_write else None,
        select_only=args.select_only,
    )
    return 0 if outcome.state == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
