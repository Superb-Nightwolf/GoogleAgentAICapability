"""Normalized, JSON-friendly contracts shared by Registry modules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ModelSource:
    """One already-trained model source ready for identity and registration.

    The SDK model object is intentionally the only non-JSON field. Experiment
    and external routes both normalize into this contract.
    """

    source_type: str
    source_id: str
    framework: str | None = None
    framework_version: str | None = None
    experiment_name: str | None = None
    experiment_run_name: str | None = None
    experiment_model: Any | None = None
    artifact_uri: str | None = None
    local_path: str | None = None
    model: Any | None = None
    payload_format: str | None = None
    serializer: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    create_time: Any | None = None


@dataclass(frozen=True)
class ModelIdentity:
    """Resolved logical model identity and its generic field values."""

    model_id: str
    display_name: str
    fields: dict[str, str]


@dataclass
class RegistrationResult:
    """Normalized result for one registered or idempotently skipped source."""

    workflow_key: str
    status: str
    mode: str
    source_type: str
    source_id: str
    framework: str | None
    model_id: str
    display_name: str
    created_new_model: bool
    resource_name: str | None = None
    versioned_resource_name: str | None = None
    version_id: str | None = None
    version_aliases: list[str] = field(default_factory=list)
    artifact_uri: str | None = None
    parent_model: str | None = None
    is_default_version: bool | None = None
    labels: dict[str, str] = field(default_factory=dict)
    lineage_artifact_name: str | None = None
    properties: dict[str, Any] | None = None
    evaluations: list[dict[str, Any]] | None = None
    copy: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the contract as a JSON-serializable dictionary where possible."""

        return asdict(self)
