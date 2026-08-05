"""Unsupported native flavor example using a LightGBM classifier."""

from __future__ import annotations

from typing import Any, Dict

import lightgbm
from lightgbm import LGBMClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from mlops.experiments.utils.logger import get_logger

_LOGGER = get_logger(__name__)


def train(test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
    """Train and evaluate a LightGBM classifier for fallback validation.

    Args:
        test_size: Fraction of the breast-cancer dataset used for evaluation.
        random_state: Seed used for data splitting and model construction.

    Returns:
        The standard experiments training-result dictionary. The returned
        LightGBM model is intended to exercise the GCS and Vertex ML Metadata
        fallback when native ``ExperimentRun.log_model`` rejects the flavor.
    """
    _LOGGER.info(
        "event=example_training_started framework=lightgbm model=%s",
        "LGBMClassifier",
    )
    data = load_breast_cancer(as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=test_size,
        random_state=random_state,
        stratify=data.target,
    )

    model = LGBMClassifier(
        n_estimators=80,
        learning_rate=0.05,
        max_depth=5,
        random_state=random_state,
        verbosity=-1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    _LOGGER.info(
        "event=example_training_completed framework=lightgbm accuracy=%.6f",
        accuracy,
    )
    return {
        "model": model,
        "params": {
            "model": "LGBMClassifier",
            "n_estimators": model.n_estimators,
            "learning_rate": model.learning_rate,
            "max_depth": model.max_depth,
            "random_state": random_state,
            "test_size": test_size,
        },
        "metrics": {
            "accuracy": accuracy,
            "precision": precision_score(y_test, predictions),
            "recall": recall_score(y_test, predictions),
            "f1": f1_score(y_test, predictions),
        },
        "classification_metrics": {
            "labels": [str(name) for name in data.target_names],
            "matrix": confusion_matrix(y_test, predictions).tolist(),
        },
        "input_example": X_test.head(5),
        "framework": "lightgbm",
        "framework_version": lightgbm.__version__,
    }
