"""Retrieval-only support for existing Vertex ModelEvaluation resources."""

from __future__ import annotations

from typing import Any


def _normalize(evaluation: Any) -> dict[str, Any]:
    """Convert an evaluation SDK object to a JSON-friendly dictionary."""

    if evaluation is None:
        return {}
    if isinstance(evaluation, dict):
        return dict(evaluation)
    if hasattr(evaluation, "to_dict"):
        return dict(evaluation.to_dict())
    return {
        "name": getattr(evaluation, "name", None),
        "resource_name": getattr(evaluation, "resource_name", None),
        "metrics": getattr(evaluation, "metrics", None),
    }


def retrieve_evaluations(backend: Any, model: Any, evaluation_id: str | None) -> list[dict[str, Any]]:
    """Retrieve one or all existing evaluations; zero results is successful."""

    if evaluation_id:
        evaluation = backend.get_evaluation(model, evaluation_id)
        return [_normalize(evaluation)] if evaluation is not None else []
    return [_normalize(item) for item in backend.list_evaluations(model)]
