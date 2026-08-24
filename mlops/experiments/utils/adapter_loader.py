"""Dynamic loading and validation of the configured adapter module."""

from __future__ import annotations

import importlib
from types import ModuleType

from mlops.experiments.config.config import AdapterError


def adapter_module_name(name: str) -> str:
    """Resolve a short adapter name to the recommended package location."""

    return name if "." in name else f"src.experiment_adapters.{name}"


def load_adapter(name: str) -> ModuleType:
    """Import an adapter and verify the two-function generic interface.

    Args:
        name: Full import path or a short name under ``src.experiment_adapters``.

    Returns:
        Imported module with callable ``prepare_runs`` and ``train_run``.
    """

    module_name = adapter_module_name(name)
    try:
        module = importlib.import_module(module_name)
    except (ImportError, ModuleNotFoundError) as exc:
        raise AdapterError(f"could not load adapter '{name}' ({module_name}): {exc}") from exc
    for function_name in ("prepare_runs", "train_run"):
        if not callable(getattr(module, function_name, None)):
            raise AdapterError(f"adapter '{name}' must define callable {function_name}()")
    return module
