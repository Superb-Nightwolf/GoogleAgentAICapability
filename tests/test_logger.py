"""Tests for capability logging configuration."""

import logging

from mlops.experiments.utils.logger import configure_logging, get_logger


def test_configure_logging_sets_level_without_duplicate_handlers():
    """Repeated configuration should reuse the capability handler."""
    config = {
        "application_logging": {
            "level": "DEBUG",
            "format": "%(levelname)s | %(name)s | %(message)s",
            "date_format": "%Y-%m-%d %H:%M:%S",
        }
    }
    base_logger = configure_logging(config)
    initial_handler_count = len(base_logger.handlers)
    configured_again = configure_logging(config)

    assert configured_again.level == logging.DEBUG
    assert len(configured_again.handlers) == initial_handler_count
    assert get_logger("sample").name == "mlops.experiments.sample"
