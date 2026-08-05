"""Load and execute a training function selected only through YAML."""

from __future__ import annotations

import importlib
from typing import Any, Dict

from mlops.experiments.types import TrainingResult, normalize_training_result
from mlops.experiments.utils.logger import get_logger

_LOGGER = get_logger(__name__)


def execute_training(config: Dict[str, Any]) -> TrainingResult:
    """Import and execute the training function selected in configuration.

    Args:
        config: Training configuration containing ``module``, ``function``, and
            optional keyword ``arguments``.

    Returns:
        A normalized training-result dictionary.

    Raises:
        ImportError: If the configured module cannot be imported.
        AttributeError: If the configured function is missing or not callable.
        TypeError: If the training result is not a mapping.
        ValueError: If the training result does not contain a model.
    """
    module_name = config["module"]
    function_name = config.get("function", "train")
    arguments = config.get("arguments", {})

    _LOGGER.info(
        "event=training_function_import_started module=%s function=%s",
        module_name,
        function_name,
    )
    module = importlib.import_module(module_name)
    function = getattr(module, function_name, None)
    if not callable(function):
        raise AttributeError(
            f"Training function '{function_name}' was not found in '{module_name}'."
        )

    _LOGGER.info(
        "event=training_started module=%s function=%s argument_count=%d",
        module_name,
        function_name,
        len(arguments),
    )
    result = normalize_training_result(function(**arguments))
    _LOGGER.info(
        "event=training_completed module=%s function=%s params=%d metrics=%d",
        module_name,
        function_name,
        len(result["params"]),
        len(result["metrics"]),
    )
    return result
