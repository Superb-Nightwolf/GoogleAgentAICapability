"""Native, serialized-artifact, and automatic model logging strategies."""

from __future__ import annotations

import hashlib
import pickle
import tempfile
from pathlib import Path
from typing import Any

from mlops.experiments.config.config import ExperimentRuntime
from mlops.experiments.utils.artifact_utils import join_artifact_uri, upload_file
from mlops.experiments.utils.naming import sanitize_resource_id
from mlops.experiments.utils.types import TrainingResult
from mlops.experiments.utils.vertex_experiment import ExperimentBackend, VertexRunSession


class NativeModelCompatibilityError(RuntimeError):
    """Signals a native logging incompatibility that may safely use artifact fallback."""


def _model_artifact_id(runtime: ExperimentRuntime) -> str:
    """Build a globally unique, Vertex-compatible artifact ID for one run."""

    base = runtime.experiment_config.get("model_artifact_id", runtime.experiment_name)
    run_digest = hashlib.sha1(runtime.run_name.encode("utf-8"), usedforsecurity=False).hexdigest()[:10]
    return sanitize_resource_id(f"{base}-{run_digest}", max_length=63, prefix_if_digit="model")


def _serialize(model: Any, path: Path, serializer: str) -> None:
    """Serialize a model using one configured serializer."""

    if serializer == "pickle":
        with path.open("wb") as stream:
            pickle.dump(model, stream)
    elif serializer == "cloudpickle":
        import cloudpickle

        with path.open("wb") as stream:
            cloudpickle.dump(model, stream)
    elif serializer == "joblib":
        import joblib

        joblib.dump(model, path)
    else:
        raise ValueError(f"unsupported serializer '{serializer}'")


def _artifact_model_logging(
    backend: ExperimentBackend,
    session: VertexRunSession,
    runtime: ExperimentRuntime,
    result: TrainingResult,
    model_config: dict[str, Any],
    native_error: str | None = None,
) -> dict[str, Any]:
    """Serialize, upload, and register a model metadata artifact."""

    if not runtime.artifact_root:
        raise ValueError("artifacts.root_uri is required for artifact model logging")
    serializer = model_config.get("serializer", "cloudpickle")
    artifact_id = _model_artifact_id(runtime)
    extension = "joblib" if serializer == "joblib" else "pkl"
    destination = join_artifact_uri(
        runtime.artifact_root,
        runtime.experiment_config.get("model_artifacts_subdir", "model-artifacts"),
        runtime.experiment_config.get("model_gcs_subdir", runtime.experiment_name),
        runtime.run_name,
        f"model.{extension}",
    )
    with tempfile.TemporaryDirectory(prefix="vertex-experiment-model-") as temp_dir:
        local_path = Path(temp_dir) / f"model.{extension}"
        _serialize(result.model, local_path, serializer)
        uri = upload_file(local_path, destination)
    metadata = {
        "framework": result.framework or runtime.configured_framework or "unknown",
        "framework_version": result.framework_version or "unknown",
        "serializer": serializer,
        **result.metadata,
    }
    resource = backend.create_model_artifact(session, artifact_id, uri, metadata)
    resource_name = getattr(resource, "resource_name", None) or getattr(resource, "name", None)
    return {
        "mode": "metadata_artifact",
        "artifact_id": artifact_id,
        "resource_name": resource_name,
        "uri": uri,
        "serializer": serializer,
        "payload_format": extension,
        "framework": metadata["framework"],
        "framework_version": metadata["framework_version"],
        "native_error": native_error,
    }


def log_model(
    backend: ExperimentBackend,
    session: VertexRunSession,
    runtime: ExperimentRuntime,
    result: TrainingResult,
) -> dict[str, Any] | None:
    """Log an optional model according to native/artifact/auto configuration."""

    model_config = runtime.experiment_config.get("logging", {}).get("model", {})
    if not model_config.get("enabled", True) or result.model is None:
        return None
    strategy = model_config.get("strategy", "auto")
    artifact_id = _model_artifact_id(runtime)
    if strategy in {"native", "auto"}:
        try:
            resource = backend.log_native_model(
                session,
                result.model,
                artifact_id,
                result.input_example if model_config.get("input_example_enabled", False) else None,
            )
            return {
                "mode": "native",
                "artifact_id": artifact_id,
                "resource_name": getattr(resource, "resource_name", None) or getattr(resource, "name", None),
                "uri": getattr(resource, "uri", None),
                "serializer": None,
                "payload_format": None,
                "framework": result.framework or runtime.configured_framework or "unknown",
                "framework_version": result.framework_version or "unknown",
                "native_error": None,
            }
        except (TypeError, ValueError, NotImplementedError, NativeModelCompatibilityError) as exc:
            if strategy == "native" or not model_config.get("fallback_to_artifact", True):
                raise
            return _artifact_model_logging(backend, session, runtime, result, model_config, str(exc))
    if strategy == "artifact":
        return _artifact_model_logging(backend, session, runtime, result, model_config)
    raise ValueError(f"unsupported model logging strategy '{strategy}'")
