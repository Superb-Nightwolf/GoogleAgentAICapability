"""Normalization of already-trained models outside Vertex AI Experiments."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from mlops.model_registry.config.config import ModelRegistrySourceError
from mlops.model_registry.utils.experiment_source import normalize_framework
from mlops.model_registry.utils.types import ModelSource


def resolve_external_source(workflow: dict[str, Any]) -> ModelSource:
    """Resolve artifact URI, local path, or project-owned Python loader input.

    Args:
        workflow: Fully merged external workflow.

    Returns:
        A normalized external source. Local/object staging occurs after identity.

    Raises:
        ModelRegistrySourceError: If a path/import/callable cannot be resolved.
    """

    config = workflow["source"]
    input_config = config["input"]
    mode = input_config["mode"]
    common = {
        "source_type": "external",
        "source_id": str(config["source_id"]),
        "framework": normalize_framework(config.get("framework")),
        "framework_version": config.get("framework_version"),
        "payload_format": config.get("payload_format"),
        "serializer": workflow.get("upload", {}).get("serializer"),
        "params": dict(config.get("params") or {}),
        "metadata": dict(config.get("metadata") or {}),
    }
    if mode == "artifact_uri":
        return ModelSource(artifact_uri=str(input_config["artifact_uri"]), **common)
    if mode == "local_path":
        path = Path(input_config["local_path"])
        if not path.is_file() and not path.is_dir():
            raise ModelRegistrySourceError(f"external local_path does not exist: {path}")
        return ModelSource(local_path=str(path.resolve()), **common)
    loader = input_config["loader"]
    try:
        module = importlib.import_module(loader["module"])
        function = getattr(module, loader["function"])
    except (ImportError, AttributeError) as exc:
        raise ModelRegistrySourceError(
            f"cannot load external provider {loader['module']}:{loader['function']}: {exc}"
        ) from exc
    if not callable(function):
        raise ModelRegistrySourceError("configured external python_loader is not callable")
    try:
        model = function(**dict(loader.get("kwargs") or {}))
    except Exception as exc:
        raise ModelRegistrySourceError(f"external python_loader failed: {exc}") from exc
    if model is None:
        raise ModelRegistrySourceError("external python_loader returned null")
    return ModelSource(model=model, **common)
