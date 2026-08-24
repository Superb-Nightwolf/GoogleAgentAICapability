"""Framework-neutral data-science functions used only by tests."""

from __future__ import annotations

from typing import Any


def train_candidate(
    candidate: dict[str, Any],
    model_config: dict[str, Any],
    *,
    write_outputs: bool,
) -> dict[str, Any]:
    """Return deterministic model-native values for a configured candidate."""

    factor_total = sum(float(value) for value in candidate.values() if isinstance(value, (int, float)))
    return {
        "native_model": None,
        "native_params": {"factor_total": factor_total, "write_outputs": write_outputs},
        "native_metrics": {"quality": float(model_config.get("base_quality", 100)) - factor_total},
        "native_framework": model_config.get("framework", "test-framework"),
        "native_metadata": {"source": "test-fixture"},
    }


def prepare_candidates(
    model_config: dict[str, Any],
    environment: str,
) -> list[dict[str, Any]]:
    """Return candidate records from model configuration for callable strategy tests."""

    return [
        {**record, "environment_factor": environment}
        for record in model_config.get("candidate_records", [])
    ]


def fail_training(
    candidate: dict[str, Any],
    model_config: dict[str, Any],
    *,
    write_outputs: bool,
) -> dict[str, Any]:
    """Raise a deterministic failure used to verify exception context."""

    raise RuntimeError("intentional data-science failure")


def load_external_model(value: int = 1) -> dict[str, int]:
    """Return an already-trained stand-in for external loader Registry tests."""

    return {"trained_model": value}
