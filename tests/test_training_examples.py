from mlops.experiments.examples.training.supported_sklearn import train as train_sklearn
from mlops.experiments.examples.training.unsupported_lightgbm import train as train_lightgbm
from mlops.experiments.types import normalize_training_result


def _validate(result_dict):
    result = normalize_training_result(result_dict)
    assert result["model"] is not None
    assert result["params"]
    assert result["metrics"]["accuracy"] >= 0.8
    assert result["classification_metrics"]["matrix"]
    return result


def test_supported_training_contract():
    result = _validate(train_sklearn())
    assert result["framework"] == "scikit-learn"


def test_unsupported_training_contract():
    result = _validate(train_lightgbm())
    assert result["framework"] == "lightgbm"
