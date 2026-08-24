"""Actual LightGBM training code, independent of experiment tracking."""

from __future__ import annotations

from typing import Any


def train_candidate(
    candidate: dict[str, Any],
    model_config: dict[str, Any],
    *,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Train and evaluate one LightGBM candidate on a built-in dataset.

    Args:
        candidate: Data-science candidate values, including maximum leaf count.
        model_config: Model-owned dataset and training configuration.
        write_outputs: Whether model-owned production output writes are allowed.

    Returns:
        A model-native result translated by the experiment adapter.
    """

    import lightgbm
    from lightgbm import LGBMRegressor
    from sklearn.datasets import load_diabetes
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.model_selection import train_test_split

    dataset_config = model_config["dataset"]
    training_config = model_config["training"]
    seed = int(dataset_config.get("random_seed", 42))
    features, target = load_diabetes(return_X_y=True)
    train_x, validation_x, train_y, validation_y = train_test_split(
        features,
        target,
        test_size=float(dataset_config.get("test_size", 0.25)),
        random_state=seed,
    )
    model = LGBMRegressor(
        num_leaves=int(candidate["num_leaves"]),
        n_estimators=int(training_config.get("n_estimators", 40)),
        n_jobs=int(training_config.get("n_jobs", 1)),
        random_state=seed,
        verbosity=-1,
    )
    model.fit(train_x, train_y)
    prediction = model.predict(validation_x)
    return {
        "estimator": model,
        "training_parameters": {
            "algorithm": training_config.get("algorithm", "lightgbm-regressor"),
            "num_leaves": int(candidate["num_leaves"]),
            "n_estimators": int(training_config.get("n_estimators", 40)),
            "n_jobs": int(training_config.get("n_jobs", 1)),
            "training_rows": len(train_x),
            "write_outputs": write_outputs,
        },
        "evaluation_metrics": {
            "validation_rmse": mean_squared_error(validation_y, prediction) ** 0.5,
            "validation_mae": mean_absolute_error(validation_y, prediction),
        },
        "framework_name": "lightgbm",
        "framework_version": lightgbm.__version__,
        "training_metadata": {
            "dataset_loader": dataset_config.get("loader", "sklearn.datasets.load_diabetes"),
            "model_package": __package__,
        },
    }
