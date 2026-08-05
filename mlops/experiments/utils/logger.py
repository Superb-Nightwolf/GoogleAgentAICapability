"""Shared logging utilities for the Vertex AI Experiments capability.

The module configures a dedicated ``mlops.experiments`` logger hierarchy so the
capability can emit consistent logs without replacing an application's root
logger configuration.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any, Mapping, Optional

LOGGER_NAME = "mlops.experiments"
DEFAULT_LOG_FORMAT = (
    "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(config: Optional[Mapping[str, Any]] = None) -> logging.Logger:
    """Configure and return the capability's base logger.

    The log level can be supplied through ``application_logging.level`` in the
    YAML configuration or through the ``MLOPS_LOG_LEVEL`` environment variable.
    The YAML value takes precedence. Existing handlers on the dedicated logger
    are reused so repeated experiment executions do not duplicate log lines.

    Args:
        config: Complete capability configuration, or ``None`` to use defaults.

    Returns:
        The configured ``mlops.experiments`` base logger.

    Raises:
        ValueError: If the configured logging level is not a valid Python level.
    """
    logging_config = dict((config or {}).get("application_logging", {}) or {})
    level_name = str(
        logging_config.get("level", os.getenv("MLOPS_LOG_LEVEL", "INFO"))
    ).upper()
    numeric_level = getattr(logging, level_name, None)
    if not isinstance(numeric_level, int):
        raise ValueError(
            "application_logging.level must be a valid Python logging level, "
            f"received '{level_name}'."
        )

    log_format = str(logging_config.get("format", DEFAULT_LOG_FORMAT))
    date_format = str(logging_config.get("date_format", DEFAULT_DATE_FORMAT))

    base_logger = logging.getLogger(LOGGER_NAME)
    base_logger.setLevel(numeric_level)
    base_logger.propagate = False

    if not base_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        base_logger.addHandler(handler)

    formatter = logging.Formatter(log_format, datefmt=date_format)
    for handler in base_logger.handlers:
        handler.setLevel(numeric_level)
        handler.setFormatter(formatter)

    logging.captureWarnings(True)
    return base_logger


def get_logger(name: str) -> logging.Logger:
    """Return a logger inside the capability logger hierarchy.

    Args:
        name: Usually the calling module's ``__name__`` value.

    Returns:
        A standard-library ``logging.Logger`` instance.
    """
    if name == LOGGER_NAME or name.startswith(f"{LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")
