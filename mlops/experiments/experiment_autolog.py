"""Functions for enabling and disabling Vertex AI Experiments autologging."""

from __future__ import annotations

from typing import Any, Mapping

from mlops.experiments.config import CapabilityConfig
from mlops.experiments.utils.logger import get_logger

_LOGGER = get_logger(__name__)


def enable_experiment_autologging(config: CapabilityConfig) -> bool:
    """Enable Vertex AI autologging when requested by configuration.

    Vertex AI autologging captures supported framework parameters and metrics
    during model training. Model objects, classification artifacts, and custom
    outputs continue to be handled by the capability's explicit logging flow.

    Args:
        config: Validated capability configuration.

    Returns:
        ``True`` when autologging was enabled, otherwise ``False``.

    Raises:
        google.api_core.exceptions.GoogleAPICallError: If the SDK cannot
            initialize the experiment tracking integration.
        ImportError: If a runtime dependency required by autologging is absent.
    """
    autolog_cfg = config["logging"]["autolog"]
    if not autolog_cfg["enabled"]:
        _LOGGER.info("event=experiment_autologging_skipped reason=disabled")
        return False

    from google.cloud import aiplatform

    _LOGGER.info("event=experiment_autologging_enable_started")
    aiplatform.autolog()
    _LOGGER.info("event=experiment_autologging_enabled")
    return True


def disable_experiment_autologging(
    config: CapabilityConfig,
    *,
    active: bool = True,
) -> bool:
    """Disable Vertex AI autologging and restore the previous tracking state.

    Args:
        config: Validated capability configuration.
        active: Whether this workflow previously enabled autologging. Passing
            ``False`` makes the function a safe no-op.

    Returns:
        ``True`` when an active autologging session was disabled, otherwise
        ``False``.

    Raises:
        google.api_core.exceptions.GoogleAPICallError: If disabling the SDK
            integration fails.
    """
    if not active:
        _LOGGER.debug(
            "event=experiment_autologging_disable_skipped reason=not_active"
        )
        return False

    from google.cloud import aiplatform

    _LOGGER.info("event=experiment_autologging_disable_started")
    aiplatform.autolog(disable=True)
    _LOGGER.info("event=experiment_autologging_disabled")
    return True


def should_disable_autologging_after_training(
    config: Mapping[str, Any],
) -> bool:
    """Return whether autologging should stop immediately after training.

    Args:
        config: Capability configuration mapping.

    Returns:
        Configured ``disable_after_training`` value. The default is ``True``
        to avoid leaking global autologging state into unrelated code.
    """
    return bool(
        config.get("logging", {})
        .get("autolog", {})
        .get("disable_after_training", True)
    )
