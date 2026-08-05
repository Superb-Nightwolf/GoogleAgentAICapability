"""Run the scikit-learn example with Vertex AI autologging enabled."""

from __future__ import annotations

from pathlib import Path

from mlops.experiments.experiment_run import execute_experiment


def main() -> None:
    """Execute the autologging example configuration."""
    config_path = (
        Path(__file__).resolve().parent
        / "configs"
        / "supported_sklearn_autolog.yaml"
    )
    execute_experiment(config_path)


if __name__ == "__main__":
    main()
