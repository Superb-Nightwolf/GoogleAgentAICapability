"""Actual scikit-learn training code, independent of experiment tracking."""

from __future__ import annotations

from typing import Any


def prepare_candidates(model_config: dict[str, Any]) -> list[dict[str, float]]:
    """Create Ridge candidates for the adapter's callable-preparation mode.

    This remains DS-owned logic: the Experiments capability only invokes the
    configured function and does not interpret ``alpha_candidates``.
    """

    values = model_config["training"]["alpha_candidates"]
    return [{"alpha": float(value)} for value in values]


def train_candidate(
    candidate: dict[str, Any],
    model_config: dict[str, Any],
    *,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Train and evaluate one Ridge candidate on a built-in dataset.

    Args:
        candidate: Data-science candidate values, including the Ridge alpha.
        model_config: Model-owned dataset and training configuration.
        write_outputs: Whether model-owned production output writes are allowed.

    Returns:
        A model-native result. The experiment adapter translates this shape into
        the generic TrainingResult contract.
    """

    from sklearn import __version__ as sklearn_version
    from sklearn.datasets import load_diabetes
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split

    dataset_config = model_config["dataset"]
    features, target = load_diabetes(return_X_y=True)
    train_x, validation_x, train_y, validation_y = train_test_split(
        features,
        target,
        test_size=float(dataset_config.get("test_size", 0.25)),
        random_state=int(dataset_config.get("random_seed", 42)),
    )
    model = Ridge(alpha=float(candidate["alpha"]))
    model.fit(train_x, train_y)
    prediction = model.predict(validation_x)
    return {
        "estimator": model,
        "training_parameters": {
            "algorithm": model_config["training"].get("algorithm", "ridge"),
            "alpha": float(candidate["alpha"]),
            "training_rows": len(train_x),
            "write_outputs": write_outputs,
        },
        "evaluation_metrics": {
            "validation_rmse": mean_squared_error(validation_y, prediction) ** 0.5,
            "validation_mae": mean_absolute_error(validation_y, prediction),
            "validation_r2": r2_score(validation_y, prediction),
        },
        "framework_name": "sklearn",
        "framework_version": sklearn_version,
        "input_sample": validation_x[:2],
        "training_metadata": {
            "dataset_loader": dataset_config.get("loader", "sklearn.datasets.load_diabetes"),
            "model_package": __package__,
        },
    }
