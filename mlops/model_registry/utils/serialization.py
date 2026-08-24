"""Generic staging for external local paths and Python-loaded model objects."""

from __future__ import annotations

import pickle
import tempfile
from pathlib import Path
from typing import Any

from mlops.experiments.utils.artifact_utils import join_artifact_uri, upload_file
from mlops.model_registry.utils.types import ModelIdentity, ModelSource


def _serialize(model: Any, destination: Path, serializer: str) -> None:
    """Serialize one Python model object with an explicitly configured format."""

    if serializer == "pickle":
        with destination.open("wb") as stream:
            pickle.dump(model, stream)
    elif serializer == "cloudpickle":
        import cloudpickle

        with destination.open("wb") as stream:
            cloudpickle.dump(model, stream)
    elif serializer == "joblib":
        import joblib

        joblib.dump(model, destination)
    else:
        raise ValueError(f"unsupported serializer '{serializer}'")


def stage_external_source(
    source: ModelSource,
    identity: ModelIdentity,
    artifact_root_uri: str,
    serializer: str,
) -> str:
    """Stage an external local/object source under stable model/source identity.

    Existing Experiment and external artifact URIs are returned unchanged. A
    directory local_path must already be a GCS URI route; only local files are
    staged by this lightweight generic implementation.

    Returns:
        Existing or newly staged artifact URI.
    """

    if source.artifact_uri:
        return source.artifact_uri
    extension = "joblib" if serializer == "joblib" else "pkl"
    if source.local_path:
        local = Path(source.local_path)
        if local.is_dir():
            raise ValueError("external local_path directories are not supported; provide artifact_uri or a model file")
        destination = join_artifact_uri(artifact_root_uri, identity.model_id, source.source_id, local.name)
        return upload_file(local, destination)
    if source.model is None:
        raise ValueError("source has no artifact_uri, local_path, or model object to stage")
    destination = join_artifact_uri(
        artifact_root_uri,
        identity.model_id,
        source.source_id,
        f"model.{extension}",
    )
    with tempfile.TemporaryDirectory(prefix="vertex-registry-model-") as temp_dir:
        local = Path(temp_dir) / f"model.{extension}"
        _serialize(source.model, local, serializer)
        return upload_file(local, destination)
