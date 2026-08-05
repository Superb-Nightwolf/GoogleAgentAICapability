"""Integration script for a natively supported scikit-learn flavor."""

from pathlib import Path

from mlops.experiments.experiment_run import execute_experiment


if __name__ == "__main__":
    config = Path(__file__).parent / "configs" / "supported_sklearn.yaml"
    print(execute_experiment(config))
