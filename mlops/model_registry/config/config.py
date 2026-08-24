"""Stable configuration constants and capability-specific exceptions."""

from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = MODULE_ROOT / "config" / "config.yaml"


class ConfigurationError(ValueError):
    """Raised when resolved Model Registry configuration is unsafe or invalid."""


class ModelRegistrySourceError(RuntimeError):
    """Raised when a configured model source cannot be resolved deterministically."""
