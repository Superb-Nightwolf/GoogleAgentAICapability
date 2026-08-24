"""Thin config-only executable for ``python -m mlops.model_registry.model_registry_driver``."""

from __future__ import annotations

from mlops.model_registry.model_registry_run import execute_model_registry_suite


def main() -> int:
    """Execute canonical YAML with no runtime model arguments."""

    result = execute_model_registry_suite()
    return 0 if result["state"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
