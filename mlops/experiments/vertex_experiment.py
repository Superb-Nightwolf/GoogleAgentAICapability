"""Functions for creating or retrieving Vertex AI Experiment resources."""

from __future__ import annotations

from typing import Any

from mlops.experiments.config import CapabilityConfig
from mlops.experiments.utils.logger import get_logger

_LOGGER = get_logger(__name__)


def _resource_name(resource: Any) -> str:
    """Return a stable resource-name string for logging and comparison."""
    return str(
        getattr(resource, "resource_name", None)
        or getattr(resource, "name", resource)
    )


def get_or_create_experiment(config: CapabilityConfig) -> Any:
    """Get or create the parent Vertex AI Experiment resource.

    The default configuration path uses the official
    ``aiplatform.Experiment.get_or_create()`` method. The separate create/reuse
    flags remain available for stricter environments that require create-only
    or get-only behavior.

    Args:
        config: Validated capability configuration.

    Returns:
        A ``google.cloud.aiplatform.Experiment`` SDK object.

    Raises:
        ValueError: If configuration disallows the required create or reuse
            operation, or if a different TensorBoard is already assigned.
        google.api_core.exceptions.GoogleAPICallError: If the Vertex API call
            fails.
    """
    from google.cloud import aiplatform

    experiment_cfg = config["experiment"]
    vertex_cfg = config["vertex_ai"]
    experiment_name = experiment_cfg["name"]
    create_if_missing = experiment_cfg["create_if_missing"]
    reuse_if_exists = experiment_cfg["reuse_if_exists"]

    _LOGGER.info(
        "event=experiment_get_or_create_started experiment=%s",
        experiment_name,
    )

    if create_if_missing and reuse_if_exists:
        experiment = aiplatform.Experiment.get_or_create(
            experiment_name=experiment_name,
            description=experiment_cfg.get("description"),
            project=vertex_cfg["project_id"],
            location=vertex_cfg["location"],
        )
        _LOGGER.info(
            "event=experiment_get_or_create_completed experiment=%s "
            "resource_name=%s",
            experiment_name,
            _resource_name(experiment),
        )
    else:
        existing = aiplatform.Experiment.get(
            experiment_name=experiment_name,
            project=vertex_cfg["project_id"],
            location=vertex_cfg["location"],
        )
        if existing is not None:
            if not reuse_if_exists:
                raise ValueError(
                    f"Experiment '{experiment_name}' already exists and reuse "
                    "is disabled."
                )
            experiment = existing
            _LOGGER.info(
                "event=experiment_reused experiment=%s resource_name=%s",
                experiment_name,
                _resource_name(experiment),
            )
        else:
            if not create_if_missing:
                raise ValueError(
                    f"Experiment '{experiment_name}' does not exist and "
                    "creation is disabled."
                )
            experiment = aiplatform.Experiment.create(
                experiment_name=experiment_name,
                description=experiment_cfg.get("description"),
                project=vertex_cfg["project_id"],
                location=vertex_cfg["location"],
            )
            _LOGGER.info(
                "event=experiment_created experiment=%s resource_name=%s",
                experiment_name,
                _resource_name(experiment),
            )

    tensorboard_resource = experiment_cfg.get("tensorboard_resource")
    if tensorboard_resource:
        current_tensorboard = experiment.get_backing_tensorboard_resource()
        if current_tensorboard is None:
            experiment.assign_backing_tensorboard(tensorboard_resource)
            _LOGGER.info(
                "event=experiment_tensorboard_assigned experiment=%s "
                "tensorboard=%s",
                experiment_name,
                tensorboard_resource,
            )
        elif _resource_name(current_tensorboard) == str(tensorboard_resource):
            _LOGGER.info(
                "event=experiment_tensorboard_reused experiment=%s "
                "tensorboard=%s",
                experiment_name,
                tensorboard_resource,
            )
        else:
            raise ValueError(
                f"Experiment '{experiment_name}' already has backing "
                f"TensorBoard '{_resource_name(current_tensorboard)}', which "
                f"does not match configured '{tensorboard_resource}'."
            )

    return experiment
