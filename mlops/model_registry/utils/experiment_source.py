"""ExperimentRun discovery and generic source-selection policies."""

from __future__ import annotations

import re
import logging
from datetime import datetime, timezone
from typing import Any

from mlops.model_registry.config.config import ModelRegistrySourceError
from mlops.model_registry.utils.identity import derive_model_identity
from mlops.model_registry.utils.types import ModelSource

LOGGER = logging.getLogger(__name__)


def _first(params: dict[str, Any], keys: list[str]) -> Any:
    """Return the first present non-empty value for configured lookup keys."""

    for key in keys:
        value = params.get(key)
        if value not in (None, ""):
            return value
    return None


def normalize_framework(value: Any) -> str | None:
    """Normalize common framework aliases while preserving unknown names."""

    if value in (None, ""):
        return None
    lowered = str(value).strip().lower()
    aliases = {
        "scikit-learn": "sklearn",
        "sklearn": "sklearn",
        "xgb": "xgboost",
        "xgboost": "xgboost",
        "tf": "tensorflow",
        "tensorflow": "tensorflow",
    }
    return aliases.get(lowered, lowered)


def _artifact_attribute(artifact: Any, name: str) -> Any:
    """Read an Artifact attribute from the wrapper or underlying resource."""

    value = getattr(artifact, name, None)
    if value is not None:
        return value
    return getattr(getattr(artifact, "gca_resource", None), name, None)


def _resolve_metadata_artifact(
    row: dict[str, Any], params: dict[str, Any], config: dict[str, Any]
) -> tuple[str | None, dict[str, Any], str | None]:
    """Resolve the Experiment-associated unsupported model Metadata Artifact.

    Artifacts are filtered by configured schema title. When an artifact ID was
    persisted by Experiments, it deterministically selects the same artifact.
    Parameter URI remains a backward-compatible fallback for historical runs.
    """

    artifact_config = config.get("metadata_artifacts", {})
    schema_titles = set(artifact_config.get("schema_titles", ["system.Model"]))
    artifacts = [
        item
        for item in row.get("artifacts", []) or []
        if _artifact_attribute(item, "schema_title") in schema_titles
    ]
    expected_id = _first(params, artifact_config.get("artifact_id_param_keys", ["model.artifact_id"]))
    if expected_id:
        expected = str(expected_id)
        matched = []
        for item in artifacts:
            identifiers = {
                str(_artifact_attribute(item, field) or "")
                for field in ("resource_id", "name", "resource_name", "display_name")
            }
            if any(value == expected or value.endswith(f"/{expected}") for value in identifiers):
                matched.append(item)
        if matched:
            artifacts = matched
    strategy = artifact_config.get("strategy", "artifact_id")
    if len(artifacts) > 1 and strategy != "first":
        raise ModelRegistrySourceError(
            f"ExperimentRun '{row['run_name']}' has multiple matching model Metadata Artifacts"
        )
    artifact = artifacts[0] if artifacts else None
    if artifact is None:
        return None, {}, None
    metadata = dict(_artifact_attribute(artifact, "metadata") or {})
    resource_name = _artifact_attribute(artifact, "resource_name") or _artifact_attribute(artifact, "name")
    return _artifact_attribute(artifact, "uri"), metadata, resource_name


def _to_source(experiment_name: str, row: dict[str, Any], config: dict[str, Any]) -> ModelSource:
    """Convert one backend-normalized ExperimentRun row to ModelSource."""

    params = dict(row.get("params") or {})
    run_name = str(row["run_name"])
    # Discovery must also work for historical/project-owned runs that did not
    # explicitly log these generic identity parameters.
    params.setdefault("experiment.name", experiment_name)
    params.setdefault("experiment.run_name", run_name)
    models = list(row.get("experiment_models") or [])
    model_policy = config.get("multiple_models", {}).get("strategy", "error")
    if len(models) > 1:
        if model_policy == "first":
            models = models[:1]
        elif model_policy == "artifact_id":
            expected = config.get("multiple_models", {}).get("artifact_id")
            models = [m for m in models if getattr(m, "artifact_id", None) == expected or getattr(m, "name", None) == expected]
            if len(models) != 1:
                raise ModelRegistrySourceError(
                    f"ExperimentRun '{run_name}' did not resolve exactly one configured ExperimentModel"
                )
        else:
            raise ModelRegistrySourceError(
                f"ExperimentRun '{run_name}' has {len(models)} ExperimentModels; configure a deterministic strategy"
            )
    artifact_uri, artifact_metadata, artifact_resource_name = _resolve_metadata_artifact(
        row, params, config
    )
    artifact_uri = artifact_uri or _first(params, config.get("artifact_uri_param_keys", []))
    lookup_values = {**artifact_metadata, **params}
    framework = normalize_framework(_first(lookup_values, config.get("framework_param_keys", [])))
    configured_framework = normalize_framework(config.get("framework"))
    strict = bool(config.get("strict_framework", False))
    if framework and configured_framework and framework != configured_framework and strict:
        raise ModelRegistrySourceError(
            f"ExperimentRun '{run_name}' framework '{framework}' differs from configured '{configured_framework}'"
        )
    if framework and configured_framework and framework != configured_framework and not strict:
        LOGGER.warning(
            "event=model_registry_framework_mismatch run_name=%r discovered=%r configured=%r precedence=discovered",
            run_name,
            framework,
            configured_framework,
        )
    framework = framework or configured_framework
    source_id = f"{experiment_name}:{run_name}"
    return ModelSource(
        source_type="experiment",
        source_id=source_id,
        framework=framework,
        framework_version=_first(lookup_values, config.get("framework_version_param_keys", [])),
        experiment_name=experiment_name,
        experiment_run_name=run_name,
        experiment_model=models[0] if models else None,
        artifact_uri=str(artifact_uri) if artifact_uri else None,
        payload_format=_first(lookup_values, config.get("payload_format_param_keys", [])),
        serializer=_first(lookup_values, config.get("serializer_param_keys", [])),
        params=params,
        metadata={
            **artifact_metadata,
            **dict(row.get("metadata") or {}),
            **({"model_artifact_resource_name": artifact_resource_name} if artifact_resource_name else {}),
        },
        create_time=row.get("create_time"),
    )


def _is_complete(row: dict[str, Any]) -> bool:
    """Return whether a normalized SDK state represents COMPLETE."""

    state = str(row.get("state", "")).upper()
    return state == "COMPLETE" or state.endswith(".COMPLETE") or state.endswith("_COMPLETE")


def _timestamp(source: ModelSource) -> datetime:
    """Return a comparable timestamp, using epoch only when SDK time is absent."""

    value = source.create_time
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return datetime.fromtimestamp(0, tz=timezone.utc)


def _select_rows(rows: list[dict[str, Any]], selection: dict[str, Any]) -> list[dict[str, Any]]:
    """Apply completed, champion, or exact-run selection to normalized rows."""

    mode = selection.get("mode", "completed_runs")
    if mode == "specific_run":
        selected = [row for row in rows if row.get("run_name") == selection["run_name"]]
        if len(selected) != 1:
            raise ModelRegistrySourceError(f"specific ExperimentRun '{selection['run_name']}' was not found")
        return selected
    completed = [row for row in rows if _is_complete(row)]
    regex = selection.get("run_name_regex")
    if regex:
        try:
            completed = [row for row in completed if re.search(regex, str(row.get("run_name", "")))]
        except re.error as exc:
            raise ModelRegistrySourceError(f"invalid run_name_regex: {exc}") from exc
    if mode == "champion":
        key = selection.get("stage_param_key", "selection.stage")
        value = selection.get("champion_value", "champion")
        champions = [row for row in completed if (row.get("params") or {}).get(key) == value]
        if len(champions) > 1 and selection.get("require_unique_champion", True):
            raise ModelRegistrySourceError(f"multiple champion runs found for parameter '{key}'")
        if not champions and selection.get("allow_metric_fallback", False):
            metric = selection["selection_metric"]
            direction = selection.get("selection_direction", "minimize")
            candidates = [row for row in completed if metric in (row.get("metrics") or {})]
            if candidates:
                champions = [
                    sorted(candidates, key=lambda row: float(row["metrics"][metric]), reverse=direction == "maximize")[0]
                ]
        if not champions:
            raise ModelRegistrySourceError("no champion ExperimentRun matched configured selection")
        return champions[:1] if selection.get("require_unique_champion", True) else champions
    return completed


def resolve_experiment_sources(backend: Any, workflow: dict[str, Any]) -> list[ModelSource]:
    """Discover, select, enrich, and normalize ExperimentRun model sources.

    Args:
        backend: Registry backend exposing ``list_experiment_runs``.
        workflow: Fully merged workflow configuration.

    Returns:
        Selected sources, optionally reduced to latest per logical identity.

    Raises:
        ModelRegistrySourceError: If selection or model discovery is ambiguous.
    """

    source_config = workflow["source"]
    experiment_name = source_config["experiment_name"]
    selection = source_config.get("selection", {})
    rows = backend.list_experiment_runs(experiment_name)
    selected = _select_rows(rows, selection)
    sources = [_to_source(experiment_name, row, workflow.get("experiment_source", {})) for row in selected]
    if selection.get("latest_per_model_identity", False):
        latest: dict[str, ModelSource] = {}
        for source in sources:
            model_id = derive_model_identity(workflow["identity"], source).model_id
            if model_id not in latest or _timestamp(source) > _timestamp(latest[model_id]):
                latest[model_id] = source
        sources = list(latest.values())
    max_runs = selection.get("max_runs")
    if max_runs is not None:
        sources = sorted(sources, key=_timestamp, reverse=True)[:max_runs]
    if not sources and not selection.get("allow_empty", False):
        raise ModelRegistrySourceError(f"Experiment '{experiment_name}' produced no selected runs")
    return sources
