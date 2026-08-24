"""Config-only orchestration API for generic Model Registry workflows."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from collections.abc import Iterator
from typing import Any

from mlops.model_registry.config.config import DEFAULT_CONFIG_PATH
from mlops.model_registry.utils.config_loader import load_config
from mlops.model_registry.utils.config_validator import select_workflow_keys, validate_config
from mlops.model_registry.utils.credentials import initialize_vertex
from mlops.model_registry.utils.experiment_source import resolve_experiment_sources
from mlops.model_registry.utils.experiment_discovery import (
    discover_experiment_names,
    expand_discovered_workflows,
)
from mlops.model_registry.utils.external_source import resolve_external_source
from mlops.model_registry.utils.identity import derive_model_identity
from mlops.model_registry.utils.logger import configure_logging, event
from mlops.model_registry.utils.model_copy import copy_if_enabled
from mlops.model_registry.utils.model_evaluations import retrieve_evaluations
from mlops.model_registry.utils.model_queries import (
    list_registered_models,
    model_properties,
    retrieve_model,
    update_model_metadata,
)
from mlops.model_registry.utils.model_upload import register_source
from mlops.model_registry.utils.types import RegistrationResult
from mlops.model_registry.utils.vertex_backend import VertexRegistryBackend

LOGGER = logging.getLogger(__name__)

_TRANSIENT_ERROR_NAMES = {
    "Aborted",
    "DeadlineExceeded",
    "InternalServerError",
    "ResourceExhausted",
    "ServiceUnavailable",
    "TooManyRequests",
}


def _retry_transient(operation: Any, retry: dict[str, Any], description: str) -> Any:
    """Retry only recognized transient SDK failures with bounded backoff."""

    attempts = int(retry.get("max_attempts", 1))
    delay = float(retry.get("initial_delay_seconds", 0))
    multiplier = float(retry.get("multiplier", 1))
    maximum = float(retry.get("max_delay_seconds", delay))
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as exc:
            if exc.__class__.__name__ not in _TRANSIENT_ERROR_NAMES or attempt == attempts:
                raise
            LOGGER.warning(
                "event=model_registry_transient_retry operation=%r attempt=%d error=%r",
                description,
                attempt,
                str(exc),
            )
            if delay > 0:
                time.sleep(delay)
            delay = min(maximum, delay * multiplier)
    raise RuntimeError(f"unreachable retry state for {description}")


def _batches(values: list[Any], size: int) -> Iterator[list[Any]]:
    """Split workflow entries into deterministic bounded batches."""

    for index in range(0, len(values), size):
        yield values[index : index + size]


def _resolve_sources(backend: Any, workflow: dict[str, Any]) -> list[Any]:
    """Route a workflow to its configured Experiment or external source resolver."""

    if workflow["source"]["type"] == "experiment":
        return resolve_experiment_sources(backend, workflow)
    return [resolve_external_source(workflow)]


def _post_actions(backend: Any, model: Any, result: RegistrationResult, config: dict[str, Any]) -> None:
    """Apply enabled metadata/properties/evaluation/copy actions to one version."""

    metadata = config.get("metadata_update", {})
    if metadata.get("enabled", False):
        update_config = {key: metadata.get(key) for key in ("display_name", "description", "labels")}
        model, result.properties = update_model_metadata(backend, model, update_config)
    if config.get("properties", {}).get("enabled", True):
        result.properties = model_properties(model)
    evaluations = config.get("evaluations", {})
    if evaluations.get("enabled", False):
        result.evaluations = retrieve_evaluations(backend, model, evaluations.get("evaluation_id"))
    result.copy = copy_if_enabled(backend, model, config.get("copy", {}))


def _management(backend: Any, config: dict[str, Any]) -> dict[str, Any]:
    """Execute independent, config-only list/inspect management operations."""

    output: dict[str, Any] = {"list_models": [], "inspect_models": []}
    list_config = config.get("list_models", {})
    if list_config.get("enabled", False):
        output["list_models"] = list_registered_models(backend, list_config)
    for inspection in config.get("inspect_models", []):
        if not inspection.get("enabled", False):
            continue
        version = inspection.get("version")
        version = None if version in (None, "default") else str(version)
        model, properties = retrieve_model(backend, inspection["model_name"], version)
        item: dict[str, Any] = {"properties": properties}
        update = inspection.get("update_metadata", {})
        if update.get("enabled", False):
            model, item["properties"] = update_model_metadata(backend, model, update)
        evaluations = inspection.get("evaluations", {})
        if evaluations.get("enabled", False):
            item["evaluations"] = retrieve_evaluations(backend, model, evaluations.get("evaluation_id"))
        item["copy"] = copy_if_enabled(backend, model, inspection.get("copy", {}))
        output["inspect_models"].append(item)
    return output


def _execute_resolved_config(config: dict[str, Any], backend: Any) -> dict[str, Any]:
    """Execute an already-loaded config with an injectable backend for tests."""

    validate_config(config)
    configure_logging(config.get("application_logging"))
    if not config.get("enabled", True):
        event(LOGGER, "model_registry_capability_disabled")
        return {"state": "COMPLETE", "workflows": {}, "management": {}}
    initialize_vertex(backend, config["vertex_ai"])
    keys = select_workflow_keys(config)
    execution = config.get("execution", {})
    continue_workflows = bool(execution.get("continue_on_workflow_failure", False))
    retry = execution.get("retry", {})
    safeguards = execution.get("safeguards", {})
    configured_experiment_names = {
        str(config["registry_models"][key]["source"]["experiment_name"])
        for key in keys
        if config["registry_models"][key]["source"]["type"] == "experiment"
    }
    discovery = config.get("experiment_discovery", {})
    discovered_names = _retry_transient(
        lambda: discover_experiment_names(backend, discovery, configured_experiment_names),
        retry,
        "experiment discovery",
    )
    workflow_entries = [(key, config["registry_models"][key]) for key in keys]
    workflow_entries.extend(expand_discovered_workflows(discovery, discovered_names))
    experiment_count = sum(
        1 for _, workflow in workflow_entries if workflow["source"]["type"] == "experiment"
    )
    max_experiments = int(safeguards.get("max_experiments", 10000))
    if experiment_count > max_experiments:
        raise RuntimeError(
            f"resolved Experiment count {experiment_count} exceeds "
            f"execution.safeguards.max_experiments={max_experiments}"
        )
    batch_size = int(safeguards.get("batch_size", 100))
    max_runs_per_experiment = int(safeguards.get("max_runs_per_experiment", 1000))
    max_total_registrations = int(safeguards.get("max_total_registrations", 100000))
    planned_registrations = 0
    output: dict[str, Any] = {"state": "COMPLETE", "workflows": {}, "management": {}}
    event(
        LOGGER,
        "model_registry_suite_started",
        workflow_count=len(workflow_entries),
        discovered_experiment_count=len(discovered_names),
    )
    for batch in _batches(workflow_entries, batch_size):
        for key, workflow in batch:
            workflow_results: list[dict[str, Any]] = []
            output["workflows"][key] = workflow_results
            try:
                event(LOGGER, "model_registry_workflow_started", workflow_key=key)
                if not workflow.get("registration", {}).get("enabled", True):
                    event(LOGGER, "model_registry_workflow_completed", workflow_key=key, registration="disabled")
                    continue
                sources = _retry_transient(
                    lambda: _resolve_sources(backend, workflow),
                    retry,
                    f"source resolution for {key}",
                )
                if workflow["source"]["type"] == "experiment" and len(sources) > max_runs_per_experiment:
                    raise RuntimeError(
                        f"Experiment '{workflow['source']['experiment_name']}' selected {len(sources)} runs; "
                        f"limit is execution.safeguards.max_runs_per_experiment={max_runs_per_experiment}"
                    )
                if planned_registrations + len(sources) > max_total_registrations:
                    raise RuntimeError(
                        f"planned registration count would exceed "
                        f"execution.safeguards.max_total_registrations={max_total_registrations}"
                    )
                planned_registrations += len(sources)
                continue_sources = bool(workflow.get("continue_on_source_failure", False))
                for source in sources:
                    try:
                        identity = derive_model_identity(workflow["identity"], source)
                        event(LOGGER, "registry_identity_derived", workflow_key=key, model_id=identity.model_id)
                        result, registered = register_source(
                            backend,
                            key,
                            workflow,
                            source,
                            identity,
                            config["registry"]["artifact_root_uri"],
                        )
                        if registered is None and result.status == "SKIPPED_ALREADY_REGISTERED":
                            alias = result.version_aliases[0] if result.version_aliases else None
                            registered = backend.get_model(result.model_id, alias)
                        if registered is not None:
                            _post_actions(backend, registered, result, workflow.get("post_actions", {}))
                        workflow_results.append(result.to_dict())
                    except Exception as exc:
                        failure = RegistrationResult(
                            workflow_key=key,
                            status="FAILED",
                            mode="source_failure",
                            source_type=source.source_type,
                            source_id=source.source_id,
                            framework=source.framework,
                            model_id="unresolved",
                            display_name="unresolved",
                            created_new_model=False,
                            error=str(exc),
                        )
                        workflow_results.append(failure.to_dict())
                        if not continue_sources:
                            raise
                event(LOGGER, "model_registry_workflow_completed", workflow_key=key, result_count=len(workflow_results))
            except Exception as exc:
                output["state"] = "PARTIAL_FAILURE"
                LOGGER.exception("event=model_registry_workflow_failed workflow_key=%r", key)
                if not workflow_results:
                    workflow_results.append({"workflow_key": key, "status": "FAILED", "error": str(exc)})
                if not continue_workflows:
                    raise RuntimeError(f"registry workflow '{key}' failed: {exc}") from exc
    try:
        output["management"] = _management(backend, config.get("management", {}))
    except Exception:
        output["state"] = "PARTIAL_FAILURE"
        if not continue_workflows:
            raise
        LOGGER.exception("event=model_registry_management_failed")
    event(LOGGER, "model_registry_suite_completed", state=output["state"])
    return output


def execute_model_registry_suite(config_path: str | Path | None = None) -> dict[str, Any]:
    """Execute all config-selected Registry workflows and management operations.

    This public API intentionally accepts only a configuration path. Model IDs,
    sources, aliases, images, and workflow selection remain YAML-owned.

    Args:
        config_path: Optional YAML path; null uses the canonical module config.

    Returns:
        JSON-friendly suite state, workflow results, and management results.

    Raises:
        ConfigurationError: Before Vertex calls for invalid configuration.
        RuntimeError: When configured failure policy stops execution.
    """

    config = load_config(config_path or DEFAULT_CONFIG_PATH)
    return _execute_resolved_config(config, VertexRegistryBackend())
