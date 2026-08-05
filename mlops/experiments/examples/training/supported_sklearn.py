"""Supported flavor example using a scikit-learn classification model."""

from __future__ import annotations

from typing import Any, Dict

import sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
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
    """Train and evaluate a scikit-learn logistic-regression classifier.

    Args:
        test_size: Fraction of the Iris dataset reserved for evaluation.
        random_state: Seed used for data splitting and model construction.

    Returns:
        The standard experiments training-result dictionary containing the
        model, parameters, metrics, classification matrix, input example, and
        framework metadata.
    """
    _LOGGER.info(
        "event=example_training_started framework=scikit-learn model=%s",
        "LogisticRegression",
    )
    data = load_iris(as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=test_size,
        random_state=random_state,
        stratify=data.target,
    )

    model = LogisticRegression(max_iter=300, random_state=random_state)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    _LOGGER.info(
        "event=example_training_completed framework=scikit-learn accuracy=%.6f",
        accuracy,
    )
    return {
        "model": model,
        "params": {
            "model": "LogisticRegression",
            "max_iter": model.max_iter,
            "random_state": random_state,
            "test_size": test_size,
        },
        "metrics": {
            "accuracy": accuracy,
            "precision": precision_score(
                y_test, predictions, average="weighted"
            ),
            "recall": recall_score(y_test, predictions, average="weighted"),
            "f1": f1_score(y_test, predictions, average="weighted"),
        },
        "classification_metrics": {
            "labels": [str(name) for name in data.target_names],
            "matrix": confusion_matrix(y_test, predictions).tolist(),
        },
        "input_example": X_test.head(5),
        "framework": "scikit-learn",
        "framework_version": sklearn.__version__,
    }
