"""Optional, framework-aware Vertex autologging management."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Iterator

from mlops.experiments.utils.logger import event

LOGGER = logging.getLogger(__name__)


@contextmanager
def autologging(backend: Any, framework: str | None, config: dict[str, Any]) -> Iterator[None]:
    """Enable and optionally disable SDK autologging around adapter training.

    Unsupported backends or frameworks leave manual logging active and emit an
    explicit event instead of failing an otherwise valid experiment.
    """

    if not config.get("enabled", False):
        event(LOGGER, "autolog_disabled", framework=framework)
        yield
        return
    sdk = getattr(backend, "sdk", None)
    enabled = False
    try:
        if sdk is not None and callable(getattr(sdk, "autolog", None)):
            sdk.autolog()
            enabled = True
            event(LOGGER, "autolog_enabled", framework=framework)
        else:
            event(LOGGER, "autolog_unsupported", framework=framework)
        yield
    finally:
        if enabled and config.get("disable_after_training", True):
            disable = getattr(sdk, "autolog", None)
            if callable(disable):
                disable(disable=True)
                event(LOGGER, "autolog_disabled_after_training", framework=framework)
