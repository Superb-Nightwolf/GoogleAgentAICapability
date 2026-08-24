"""Vertex custom prediction container for serialized LightGBM estimators."""

from __future__ import annotations

import os
import pickle
import tempfile
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cloudpickle
import joblib
import numpy as np
from flask import Flask, jsonify, request
from google.cloud import storage

app = Flask(__name__)

_MODEL: Any | None = None
_MODEL_LOCK = threading.Lock()
_SUPPORTED_SUFFIXES = (".pkl", ".pickle", ".joblib")


def _select_blob(client: storage.Client, uri: str, filename: str) -> Any:
    """Resolve a GCS file URI or artifact-directory URI to one model blob."""

    parsed = urlparse(uri)
    bucket = client.bucket(parsed.netloc)
    object_name = parsed.path.lstrip("/")
    if object_name.lower().endswith(_SUPPORTED_SUFFIXES):
        return bucket.blob(object_name)
    prefix = object_name.rstrip("/")
    if prefix:
        prefix += "/"
    candidates = [
        blob
        for blob in client.list_blobs(bucket, prefix=prefix)
        if blob.name.lower().endswith(_SUPPORTED_SUFFIXES)
    ]
    preferred = [blob for blob in candidates if Path(blob.name).name == filename]
    selected = preferred or candidates
    if len(selected) != 1:
        names = [blob.name for blob in selected]
        raise RuntimeError(
            f"expected exactly one serialized model under {uri!r}; found {len(selected)}: {names}"
        )
    return selected[0]


def _materialize_model() -> Path:
    """Return a local serialized-model path from Vertex or local-test settings."""

    filename = os.getenv("MODEL_FILENAME", "model.pkl")
    local_value = os.getenv("MODEL_LOCAL_PATH")
    storage_uri = os.getenv("AIP_STORAGE_URI")
    if local_value:
        local_path = Path(local_value)
        if local_path.is_dir():
            local_path = local_path / filename
        if not local_path.is_file():
            raise RuntimeError(f"MODEL_LOCAL_PATH does not contain a model file: {local_path}")
        return local_path
    if not storage_uri:
        raise RuntimeError("AIP_STORAGE_URI or MODEL_LOCAL_PATH must be configured")
    if storage_uri.startswith("gs://"):
        client = storage.Client()
        blob = _select_blob(client, storage_uri, filename)
        suffix = Path(blob.name).suffix or ".pkl"
        destination = Path(tempfile.gettempdir()) / f"vertex-lightgbm-model{suffix}"
        blob.download_to_filename(str(destination))
        return destination
    local_path = Path(storage_uri)
    if local_path.is_dir():
        local_path = local_path / filename
    if not local_path.is_file():
        raise RuntimeError(f"AIP_STORAGE_URI does not contain a local model file: {local_path}")
    return local_path


def _deserialize(path: Path) -> Any:
    """Load artifacts written with cloudpickle, pickle, or joblib."""

    if path.suffix.lower() == ".joblib":
        return joblib.load(path)
    with path.open("rb") as stream:
        try:
            return cloudpickle.load(stream)
        except Exception:
            stream.seek(0)
            return pickle.load(stream)


def get_model() -> Any:
    """Load the model once per container process."""

    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                model = _deserialize(_materialize_model())
                if not callable(getattr(model, "predict", None)):
                    raise RuntimeError("serialized object does not provide predict()")
                _MODEL = model
    return _MODEL


def health() -> tuple[Any, int]:
    """Report healthy only after the artifact can be downloaded and loaded."""

    try:
        model = get_model()
        return jsonify({"status": "healthy", "model_type": type(model).__name__}), 200
    except Exception as exc:
        app.logger.exception("model health check failed")
        return jsonify({"status": "unhealthy", "error": str(exc)}), 503


def predict() -> tuple[Any, int]:
    """Serve the standard Vertex {instances: [...]} prediction contract."""

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "instances" not in payload:
        return jsonify({"error": "request JSON must contain 'instances'"}), 400
    instances = payload["instances"]
    if not isinstance(instances, list):
        return jsonify({"error": "instances must be a list"}), 400
    try:
        values = np.asarray(instances)
        if values.ndim == 1 and values.size:
            values = values.reshape(1, -1)
        predictions = np.asarray(get_model().predict(values)).tolist()
        return jsonify({"predictions": predictions}), 200
    except Exception as exc:
        app.logger.exception("prediction failed")
        return jsonify({"error": str(exc)}), 400


health_route = os.getenv("AIP_HEALTH_ROUTE", "/health")
predict_route = os.getenv("AIP_PREDICT_ROUTE", "/predict")
app.add_url_rule(health_route, "health", health, methods=["GET"])
app.add_url_rule(predict_route, "predict", predict, methods=["POST"])
