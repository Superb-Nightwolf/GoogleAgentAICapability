"""Native and generic model logging functions for Vertex AI ExperimentRun."""

from __future__ import annotations

import importlib
import pickle
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from mlops.experiments.config import CapabilityConfig
from mlops.experiments.utils.logger import get_logger
from mlops.experiments.utils.naming import sanitize_resource_id

ModelLogResult = Dict[str, Optional[str]]
_LOGGER = get_logger(__name__)


def _split_gcs_uri(uri: str) -> Tuple[str, str]:
    """Split a GCS URI into bucket name and optional object prefix.

    Args:
        uri: URI beginning with ``gs://``.

    Returns:
        A tuple containing the bucket name and object prefix.

    Raises:
        ValueError: If the URI is not a valid GCS URI.
    """
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected a gs:// URI, received: {uri}")
    without_scheme = uri[5:]
    bucket, separator, blob = without_scheme.partition("/")
    if not bucket:
        raise ValueError(f"Invalid GCS URI: {uri}")
    return bucket, blob.rstrip("/") if separator else ""


def _framework_version(framework: str, explicit_version: Optional[str]) -> str:
    """Resolve a framework version from an explicit value or installed module.

    Args:
        framework: Framework identifier such as ``scikit-learn`` or ``lightgbm``.
        explicit_version: Version supplied by the training function, if any.

    Returns:
        The supplied version, discovered package version, or ``unknown``.
    """
    if explicit_version:
        return explicit_version
    module_name = {
        "scikit-learn": "sklearn",
        "sklearn": "sklearn",
        "lightgbm": "lightgbm",
        "xgboost": "xgboost",
        "tensorflow": "tensorflow",
        "pytorch": "torch",
        "torch": "torch",
        "catboost": "catboost",
    }.get(framework.lower(), framework.lower())
    try:
        module = importlib.import_module(module_name)
        return str(getattr(module, "__version__", "unknown"))
    except ImportError:
        _LOGGER.debug(
            "event=framework_version_not_found framework=%s module=%s",
            framework,
            module_name,
        )
        return "unknown"


def _serialize_model(model: Any, path: Path, serializer: str) -> None:
    """Serialize a model object to a local file.

    Args:
        model: Trained model object.
        path: Destination file path.
        serializer: One of ``cloudpickle``, ``joblib``, or ``pickle``.

    Raises:
        ImportError: If the selected optional serializer is unavailable.
        pickle.PickleError: If the model cannot be serialized.
    """
    _LOGGER.info(
        "event=model_serialization_started serializer=%s path=%s",
        serializer,
        path,
    )
    if serializer == "cloudpickle":
        import cloudpickle

        with path.open("wb") as stream:
            cloudpickle.dump(model, stream)
    elif serializer == "joblib":
        import joblib

        joblib.dump(model, path)
    else:
        with path.open("wb") as stream:
            pickle.dump(model, stream)
    _LOGGER.info(
        "event=model_serialization_completed serializer=%s size_bytes=%d",
        serializer,
        path.stat().st_size,
    )


def _log_as_metadata_artifact(
    config: CapabilityConfig,
    run: Any,
    model: Any,
    *,
    framework: str,
    framework_version: Optional[str],
    native_error: Optional[str],
) -> ModelLogResult:
    """Log an unsupported model through GCS and Vertex ML Metadata.

    The model is serialized locally, uploaded to GCS, represented as a
    ``system.Model`` artifact, and associated with the experiment run through a
    metadata execution.

    Args:
        config: Validated capability configuration.
        run: Target ``aiplatform.ExperimentRun`` object.
        model: Trained model object.
        framework: Framework identifier.
        framework_version: Optional explicit framework version.
        native_error: Native ``log_model`` error that triggered the fallback.

    Returns:
        A dictionary describing the metadata artifact and GCS location.

    Raises:
        ValueError: If the configured GCS URI is invalid.
        Exception: If serialization, upload, metadata creation, or lineage
            association fails.
    """
    from google.cloud import aiplatform, storage
    from google.cloud.aiplatform_v1.types import Execution as GapicExecution

    model_cfg = config["logging"]["model"]
    vertex_cfg = config["vertex_ai"]
    unique_suffix = uuid.uuid4().hex[:8]
    artifact_id = sanitize_resource_id(
        f"{model_cfg['artifact_id']}-{unique_suffix}"
    )
    execution_id = sanitize_resource_id(f"log-{artifact_id}")

    base_uri = model_cfg.get("gcs_uri") or (
        f"{vertex_cfg['staging_bucket']}/vertex-experiments/model-artifacts"
    )
    bucket_name, base_prefix = _split_gcs_uri(base_uri)
    artifact_prefix = "/".join(
        part for part in [base_prefix, artifact_id] if part
    )

    extension = {
        "cloudpickle": "pkl",
        "pickle": "pkl",
        "joblib": "joblib",
    }[model_cfg["serializer"]]
    filename = f"model.{extension}"
    blob_name = f"{artifact_prefix}/{filename}"
    artifact_uri = f"gs://{bucket_name}/{artifact_prefix}"

    _LOGGER.info(
        "event=metadata_model_logging_started run=%s framework=%s artifact_id=%s",
        getattr(run, "name", "unknown"),
        framework,
        artifact_id,
    )
    with tempfile.TemporaryDirectory(prefix="vertex-model-") as temp_dir:
        local_file = Path(temp_dir) / filename
        _serialize_model(model, local_file, model_cfg["serializer"])
        client = storage.Client(project=vertex_cfg["project_id"])
        client.bucket(bucket_name).blob(blob_name).upload_from_filename(
            str(local_file)
        )
    _LOGGER.info(
        "event=model_uploaded_to_gcs uri=%s file=%s",
        artifact_uri,
        filename,
    )

    resolved_version = _framework_version(framework, framework_version)
    artifact = aiplatform.Artifact.create(
        schema_title="system.Model",
        resource_id=artifact_id,
        uri=artifact_uri,
        display_name=model_cfg["display_name"],
        description=(
            "Model artifact created because the model flavor is not supported "
            "by ExperimentRun.log_model()."
        ),
        metadata={
            "framework": framework,
            "framework_version": resolved_version,
            "payload_format": model_cfg["serializer"],
        },
        metadata_store_id=vertex_cfg["metadata_store_id"],
        project=vertex_cfg["project_id"],
        location=vertex_cfg["location"],
    )
    _LOGGER.info(
        "event=metadata_model_artifact_created resource_name=%s",
        getattr(artifact, "resource_name", "unknown"),
    )

    execution = aiplatform.Execution.create(
        schema_title="system.ContainerExecution",
        resource_id=execution_id,
        display_name=f"Log {model_cfg['display_name']}",
        description="Serialize and log an unsupported model flavor.",
        metadata_store_id=vertex_cfg["metadata_store_id"],
        project=vertex_cfg["project_id"],
        location=vertex_cfg["location"],
    )
    execution.assign_output_artifacts([artifact])
    run.associate_execution(execution)
    execution.update(state=GapicExecution.State.COMPLETE)
    _LOGGER.info(
        "event=metadata_model_lineage_created run=%s execution=%s",
        getattr(run, "name", "unknown"),
        getattr(execution, "resource_name", execution_id),
    )

    run.log_params(
        {
            "model.logging_mode": "metadata_artifact",
            "model.framework": framework,
            "model.framework_version": resolved_version,
            "model.payload_format": model_cfg["serializer"],
            "model.artifact_resource_name": str(artifact.resource_name),
            "model.artifact_uri": artifact_uri,
        }
    )

    return {
        "mode": "metadata_artifact",
        "resource_name": str(artifact.resource_name),
        "uri": artifact_uri,
        "native_error": native_error,
    }


def log_model(
    config: CapabilityConfig,
    run: Any,
    model: Any,
    *,
    input_example: Any = None,
    framework: Optional[str] = None,
    framework_version: Optional[str] = None,
) -> ModelLogResult:
    """Log a model natively or use the configured metadata fallback.

    Args:
        config: Validated capability configuration.
        run: Target ``aiplatform.ExperimentRun`` object.
        model: Trained model object.
        input_example: Optional sample input for native model logging.
        framework: Optional framework identifier supplied by training code.
        framework_version: Optional framework version supplied by training code.

    Returns:
        A dictionary containing logging mode, resource name, URI, and any native
        model-logging error that triggered fallback.

    Raises:
        ValueError: If ``strategy`` is ``native`` and Vertex rejects the model.
        Exception: If native logging or metadata fallback cannot complete.
    """
    model_cfg = config["logging"]["model"]
    vertex_cfg = config["vertex_ai"]
    strategy = model_cfg["strategy"]
    native_error: Optional[str] = None
    resolved_framework = framework or type(model).__module__.split(".")[0]

    _LOGGER.info(
        "event=model_logging_started run=%s strategy=%s framework=%s",
        getattr(run, "name", "unknown"),
        strategy,
        resolved_framework,
    )
    if strategy in {"auto", "native"}:
        try:
            run_identity = str(
                getattr(run, "resource_name", None)
                or getattr(run, "name", "experiment-run")
            )
            run_hash = uuid.uuid5(uuid.NAMESPACE_URL, run_identity).hex[:8]
            artifact_base = sanitize_resource_id(
                model_cfg["artifact_id"], max_length=54
            )
            native_artifact_id = sanitize_resource_id(
                f"{artifact_base}-{run_hash}"
            )
            configured_uri = model_cfg.get("gcs_uri")
            native_uri = (
                f"{str(configured_uri).rstrip('/')}/{native_artifact_id}"
                if configured_uri
                else None
            )
            artifact = run.log_model(
                model=model,
                artifact_id=native_artifact_id,
                uri=native_uri,
                input_example=(
                    input_example
                    if model_cfg["input_example_enabled"]
                    else None
                ),
                display_name=model_cfg["display_name"],
                metadata_store_id=vertex_cfg["metadata_store_id"],
                project=vertex_cfg["project_id"],
                location=vertex_cfg["location"],
                staging_bucket=vertex_cfg["staging_bucket"],
            )
            resource_name = getattr(
                artifact, "resource_name", None
            ) or getattr(artifact, "name", str(artifact))
            artifact_uri = getattr(artifact, "uri", None)
            resolved_version = _framework_version(
                resolved_framework, framework_version
            )
            run.log_params(
                {
                    "model.logging_mode": "native",
                    "model.framework": resolved_framework,
                    "model.framework_version": resolved_version,
                    "model.artifact_resource_name": str(resource_name),
                    "model.artifact_uri": str(artifact_uri or ""),
                }
            )
            _LOGGER.info(
                "event=native_model_logging_completed resource_name=%s uri=%s",
                resource_name,
                artifact_uri,
            )
            return {
                "mode": "native",
                "resource_name": str(resource_name),
                "uri": artifact_uri,
                "native_error": None,
            }
        except ValueError as exc:
            if strategy == "native":
                _LOGGER.exception(
                    "event=native_model_logging_failed strategy=native"
                )
                raise
            native_error = str(exc)
            _LOGGER.warning(
                "event=native_model_logging_unsupported fallback=metadata_artifact "
                "error=%s",
                native_error,
            )

    return _log_as_metadata_artifact(
        config,
        run,
        model,
        framework=resolved_framework,
        framework_version=framework_version,
        native_error=native_error,
    )
