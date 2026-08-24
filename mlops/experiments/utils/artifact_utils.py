"""Artifact URI creation and local/GCS upload operations."""

from __future__ import annotations

import shutil
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from mlops.experiments.utils.naming import sanitize_resource_id


def join_artifact_uri(root_uri: str, *parts: Any) -> str:
    """Join a root with safe hierarchy components while preserving extensions.

    Configured values may contain slash-separated hierarchy. Every segment is
    sanitized independently; traversal markers are never preserved.
    """

    clean_parts: list[str] = []
    for part in parts:
        if part in (None, ""):
            continue
        for segment in re.split(r"[\\/]+", str(part)):
            cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", segment).strip("._-")
            clean_parts.append(cleaned or "artifact")
    return "/".join([root_uri.rstrip("/"), *clean_parts])


def upload_file(source: Path, destination_uri: str) -> str:
    """Upload a file to ``gs://`` or copy it under a local artifact root.

    The Google Cloud Storage dependency is imported only for GCS destinations,
    allowing local development and unit tests without cloud credentials.
    """

    if destination_uri.startswith("gs://"):
        from google.cloud import storage

        parsed = urlparse(destination_uri)
        blob_name = parsed.path.lstrip("/")
        client = storage.Client()
        client.bucket(parsed.netloc).blob(blob_name).upload_from_filename(str(source))
        return destination_uri
    destination = Path(destination_uri)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return str(destination.resolve())


def log_artifacts(
    backend: Any,
    session: Any,
    runtime: Any,
    artifacts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Upload and associate adapter-provided artifacts with an ExperimentRun.

    Each item may provide an existing ``uri`` or a local ``path``. Local files
    are copied beneath the configured artifact root. Optional keys are
    ``display_name``, ``schema_title``, and ``metadata``.

    Args:
        backend: Experiment backend that can create and associate metadata artifacts.
        session: Active ExperimentRun session.
        runtime: Current ``ExperimentRuntime``.
        artifacts: Validated artifact dictionaries from ``TrainingResult``.

    Returns:
        Metadata dictionaries containing resource names and final URIs.
    """

    logged: list[dict[str, Any]] = []
    for index, item in enumerate(artifacts):
        uri = item.get("uri")
        source_value = item.get("path")
        source = Path(source_value) if source_value else None
        if source is not None:
            if not source.is_file():
                raise ValueError(f"artifact path does not exist: {source}")
            if not runtime.artifact_root:
                raise ValueError("artifacts.root_uri is required to upload local result artifacts")
            uri = upload_file(
                source,
                join_artifact_uri(runtime.artifact_root, "run-artifacts", runtime.run_name, source.name),
            )
        if not uri:
            raise ValueError(f"artifact[{index}] requires 'uri' or 'path'")
        display_name = sanitize_resource_id(item.get("display_name") or (source.name if source else f"artifact-{index + 1}"))
        resource = backend.create_artifact(
            session,
            display_name,
            str(uri),
            str(item.get("schema_title", "system.Artifact")),
            dict(item.get("metadata") or {}),
        )
        logged.append(
            {
                "display_name": display_name,
                "resource_name": getattr(resource, "resource_name", None) or getattr(resource, "name", None),
                "uri": str(uri),
            }
        )
    return logged
