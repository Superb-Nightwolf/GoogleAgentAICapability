"""Integration script for an unsupported LightGBM flavor."""

from pathlib import Path

from mlops.experiments.experiment_run import execute_experiment


if __name__ == "__main__":
    config = Path(__file__).parent / "configs" / "unsupported_lightgbm.yaml"
    print(execute_experiment(config))
