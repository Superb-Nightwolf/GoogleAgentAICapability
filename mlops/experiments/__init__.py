"""Configuration-driven Vertex AI Experiments capability."""

from __future__ import annotations

from typing import Any

__all__ = ["execute_experiments"]


def __getattr__(name: str) -> Any:
    """Load the public API lazily so ``python -m ...experiment_driver`` is clean."""

    if name == "execute_experiments":
        from mlops.experiments.experiment_driver import execute_experiments

        return execute_experiments
    raise AttributeError(name)
