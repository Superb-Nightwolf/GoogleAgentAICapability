"""Command-line entry point for run comparison and champion selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from mlops.experiments.config import load_config
from mlops.experiments.experiment_comparison import select_champion_run
from mlops.experiments.utils.logger import configure_logging, get_logger

_LOGGER = get_logger(__name__)


def compare_and_select(config_path: str | Path) -> Dict[str, Any]:
    """Compare existing runs and apply the configured champion selection.

    Args:
        config_path: Path to the experiment YAML configuration.

    Returns:
        Champion-selection result dictionary.

    Raises:
        ValueError: If the configured experiment does not exist or no eligible
            run can be selected.
    """
    from google.cloud import aiplatform

    config = load_config(config_path)
    configure_logging(config)
    vertex_cfg = config["vertex_ai"]
    experiment_cfg = config["experiment"]

    aiplatform.init(
        project=vertex_cfg["project_id"],
        location=vertex_cfg["location"],
        staging_bucket=vertex_cfg["staging_bucket"],
    )
    experiment = aiplatform.Experiment.get(
        experiment_name=experiment_cfg["name"],
        project=vertex_cfg["project_id"],
        location=vertex_cfg["location"],
    )
    if experiment is None:
        raise ValueError(
            f"Experiment '{experiment_cfg['name']}' does not exist."
        )
    _LOGGER.info(
        "event=compare_only_execution_started experiment=%s",
        experiment_cfg["name"],
    )
    return select_champion_run(config, experiment)


def main() -> None:
    """Parse CLI arguments and print the champion-selection result."""
    parser = argparse.ArgumentParser(
        description="Compare Vertex AI Experiment runs and select a champion."
    )
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()
    result = compare_and_select(args.config)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
