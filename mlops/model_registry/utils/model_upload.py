"""Versioning, idempotency, native registration, and artifact upload."""

from __future__ import annotations

import hashlib
from typing import Any

from mlops.experiments.utils.config_loader import deep_merge
from mlops.model_registry.utils.naming import sanitize_alias, sanitize_labels, sanitize_model_id
from mlops.model_registry.utils.serialization import stage_external_source
from mlops.model_registry.utils.types import ModelIdentity, ModelSource, RegistrationResult


def source_alias(source_id: str, prefix: str = "source") -> str:
    """Create a deterministic Vertex-safe alias for idempotency lookup."""

    digest = hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:20]
    return sanitize_alias(f"{prefix}-{digest}")


def _format_value(value: Any, identity: ModelIdentity, source: ModelSource) -> str:
    """Render configured metadata templates from generic fields/source values."""

    context = {
        **identity.fields,
        "model_id": identity.model_id,
        "source_id": source.source_id,
        "source_type": source.source_type,
        "framework": source.framework or "unknown",
        "experiment_name": source.experiment_name or "external",
        "experiment_run_name": source.experiment_run_name or "external",
        "source_alias": source_alias(source.source_id),
    }
    return str(value).format_map(context)


def resolve_labels(config: dict[str, Any], identity: ModelIdentity, source: ModelSource) -> dict[str, str]:
    """Render and sanitize fully config-driven labels."""

    rendered = {key: _format_value(value, identity, source) for key, value in config.items()}
    return sanitize_labels(rendered)


def _versioning_plan(backend: Any, model_id: str, config: dict[str, Any]) -> tuple[Any | None, str | None, bool]:
    """Resolve new-model/new-version semantics before any registration write."""

    existing = backend.get_model_or_none(model_id)
    mode = config.get("mode", "auto")
    if mode == "new_model" and existing is not None:
        raise RuntimeError(f"logical model '{model_id}' already exists but versioning.mode=new_model")
    if mode == "new_version" and existing is None:
        raise RuntimeError(f"logical model '{model_id}' does not exist but versioning.mode=new_version")
    return existing, (getattr(existing, "resource_name", None) or model_id if existing else None), existing is None


def _already_registered(backend: Any, model_id: str, alias: str, existing: Any | None) -> bool:
    """Check source alias only within the resolved logical model."""

    if existing is None:
        return False
    return any(alias in list(getattr(version, "version_aliases", []) or []) for version in backend.list_versions(model_id))


def _serving_config(workflow: dict[str, Any], framework: str | None) -> dict[str, Any]:
    """Resolve supported/unsupported framework container configuration."""

    supported = workflow.get("supported_frameworks", {})
    unsupported = workflow.get("unsupported_frameworks", {})
    resolved = deep_merge(unsupported.get("default", {}), unsupported.get(framework, {}))
    if framework in supported and supported[framework].get("enabled", False):
        resolved = deep_merge(resolved, supported[framework])
    return resolved


def register_source(
    backend: Any,
    workflow_key: str,
    workflow: dict[str, Any],
    source: ModelSource,
    identity: ModelIdentity,
    artifact_root_uri: str,
) -> tuple[RegistrationResult, Any | None]:
    """Register or idempotently skip one normalized source.

    Native ExperimentModels use ``register_model`` directly. Every other route
    reuses/stages an artifact and calls high-level ``Model.upload``.

    Returns:
        Normalized result and registered SDK model (null for a skip).
    """

    versioning = workflow.get("versioning", {})
    existing, parent_model, created_new = _versioning_plan(backend, identity.model_id, versioning)
    idempotency = versioning.get("idempotency", {})
    deterministic_alias = source_alias(source.source_id, idempotency.get("alias_prefix", "source"))
    if idempotency.get("enabled", True) and _already_registered(
        backend, identity.model_id, deterministic_alias, existing
    ):
        if idempotency.get("skip_if_already_registered", True):
            return (
                RegistrationResult(
                    workflow_key=workflow_key,
                    status="SKIPPED_ALREADY_REGISTERED",
                    mode="idempotent_skip",
                    source_type=source.source_type,
                    source_id=source.source_id,
                    framework=source.framework,
                    model_id=identity.model_id,
                    display_name=identity.display_name,
                    created_new_model=False,
                    parent_model=parent_model,
                    version_aliases=[deterministic_alias],
                    artifact_uri=source.artifact_uri,
                ),
                None,
            )
        raise RuntimeError(f"source '{source.source_id}' is already registered under '{identity.model_id}'")
    aliases = [sanitize_alias(item) for item in versioning.get("version_aliases", [])]
    if idempotency.get("enabled", True):
        aliases.append(deterministic_alias)
    aliases = list(dict.fromkeys(aliases))
    metadata = workflow.get("metadata", {})
    labels = resolve_labels(metadata.get("labels", {}), identity, source)
    raw_version_description = versioning.get("version_description")
    raw_description = metadata.get("description")
    common = {
        "model_id": identity.model_id if created_new else None,
        "parent_model": parent_model,
        "is_default_version": bool(versioning.get("is_default_version", True)),
        "version_aliases": aliases,
        "version_description": (
            _format_value(raw_version_description, identity, source)
            if raw_version_description is not None
            else None
        ),
        "display_name": identity.display_name,
        "description": (
            _format_value(raw_description, identity, source) if raw_description is not None else None
        ),
        "labels": labels,
        "sync": bool(workflow.get("upload", {}).get("sync", True)),
    }
    common = {key: value for key, value in common.items() if value is not None}
    lineage_artifact_name: str | None = None
    if source.experiment_model is not None:
        serving = _serving_config(workflow, source.framework)
        image = serving.get("serving_container_image_uri")
        if image:
            common["serving_container_image_uri"] = image
        registered = backend.register_experiment_model(source.experiment_model, common)
        route = "experiment_model"
        artifact_uri = source.artifact_uri or getattr(source.experiment_model, "uri", None)
    else:
        artifact_uri = stage_external_source(
            source,
            identity,
            artifact_root_uri,
            workflow.get("upload", {}).get("serializer", "cloudpickle"),
        )
        serving = _serving_config(workflow, source.framework)
        image = serving.get("serving_container_image_uri")
        if not image:
            raise RuntimeError(
                f"workflow '{workflow_key}' source framework '{source.framework}' requires serving_container_image_uri"
            )
        upload_kwargs = {**common, "artifact_uri": artifact_uri, "serving_container_image_uri": image}
        for key in (
            "serving_container_predict_route",
            "serving_container_health_route",
            "serving_container_ports",
            "serving_container_command",
            "serving_container_args",
            "serving_container_environment_variables",
        ):
            if serving.get(key) is not None:
                upload_kwargs[key] = serving[key]
        if source.source_type == "external":
            logging_config = workflow.get("external_source", {}).get("logging", {})
            if logging_config.get("enabled", True):
                raw_artifact_id = _format_value(
                    logging_config.get("artifact_id_template", "{model_id}-{source_alias}"),
                    identity,
                    source,
                )
                artifact_id = sanitize_model_id(raw_artifact_id)
                lineage_metadata = {
                    "source_id": source.source_id,
                    "source_type": source.source_type,
                    "framework": source.framework or "unknown",
                    "framework_version": source.framework_version or "unknown",
                    "serializer": source.serializer or workflow.get("upload", {}).get("serializer", "unknown"),
                    "payload_format": source.payload_format or "unknown",
                    **{
                        key: _format_value(value, identity, source)
                        for key, value in (logging_config.get("metadata") or {}).items()
                    },
                }
                lineage_artifact = backend.create_external_model_artifact(
                    artifact_id,
                    artifact_uri,
                    logging_config.get("schema_title", "system.Model"),
                    lineage_metadata,
                )
                lineage_artifact_name = getattr(lineage_artifact, "resource_name", None) or getattr(
                    lineage_artifact, "name", None
                )
        registered = backend.upload_model(upload_kwargs)
        route = "artifact_upload"
    result = RegistrationResult(
        workflow_key=workflow_key,
        status="REGISTERED",
        mode=route,
        source_type=source.source_type,
        source_id=source.source_id,
        framework=source.framework,
        model_id=identity.model_id,
        display_name=identity.display_name,
        created_new_model=created_new,
        resource_name=getattr(registered, "resource_name", None),
        versioned_resource_name=getattr(registered, "versioned_resource_name", None),
        version_id=getattr(registered, "version_id", None),
        version_aliases=list(getattr(registered, "version_aliases", aliases) or aliases),
        artifact_uri=artifact_uri,
        parent_model=parent_model,
        is_default_version=bool(versioning.get("is_default_version", True)),
        labels=labels,
        lineage_artifact_name=lineage_artifact_name,
    )
    return result, registered
