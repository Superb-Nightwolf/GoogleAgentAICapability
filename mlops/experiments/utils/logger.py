"""Application logging helpers with consistent event fields."""

from __future__ import annotations

import logging
from typing import Any


def configure_logging(config: dict[str, Any] | None = None) -> None:
    """Configure process logging from the optional application_logging block."""

    settings = config or {}
    logging.basicConfig(
        level=getattr(logging, str(settings.get("level", "INFO")).upper(), logging.INFO),
        format=settings.get("format", "%(asctime)s | %(levelname)s | %(name)s | %(message)s"),
        datefmt=settings.get("date_format", "%Y-%m-%d %H:%M:%S"),
    )


def event(logger: logging.Logger, event_name: str, **fields: Any) -> None:
    """Log an event as compact key/value text suitable for collection systems."""

    rendered = " ".join(f"{key}={value!r}" for key, value in fields.items() if value is not None)
    logger.info("event=%s%s", event_name, f" {rendered}" if rendered else "")

