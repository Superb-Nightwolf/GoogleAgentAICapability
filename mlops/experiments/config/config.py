"""Typed configuration, runtime, and outcome contracts for experiments.

The YAML remains the public configuration format. These dataclasses represent
runtime values that benefit from an explicit, documented shape without forcing
users to construct Python configuration objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ConfigurationError(ValueError):
    """Raised when configuration cannot safely drive an experiment execution."""


class AdapterError(RuntimeError):
    """Raised when an adapter cannot be loaded or violates its public contract."""


class ExperimentExecutionError(RuntimeError):
    """Raised when a configured experiment or run cannot complete."""


@dataclass(frozen=True)
class RunNamingConfig:
    """Controls construction of an ExperimentRun name.

    Attributes:
        components: Prepared-run or experiment fields included in order.
        append_timestamp: Whether to append a UTC timestamp.
        max_length: Maximum Vertex-safe name length.
    """

    components: tuple[str, ...] = ("use_case", "model_family", "scope", "iteration", "entity")
    append_timestamp: bool = True
    max_length: int = 128


@dataclass(frozen=True)
class ExperimentRuntime:
    """Resolved values required while executing one prepared candidate.

    Attributes:
        experiment_key: YAML mapping key identifying the definition.
        experiment_name: Vertex Experiment resource ID.
        run_name: Vertex ExperimentRun resource ID.
        environment: Deployment environment such as ``dev`` or ``prod``.
        adapter_name: Import path or short adapter module name.
        configured_framework: Framework declared by configuration.
        iteration: Optional iteration/candidate marker supplied by the adapter.
        run_id: Optional suite-level correlation identifier.
        prepared: Adapter-owned input for this candidate.
        experiment_config: Fully resolved experiment configuration.
        artifact_root: Optional local path or ``gs://`` artifact root.
    """

    experiment_key: str
    experiment_name: str
    run_name: str
    environment: str
    adapter_name: str
    configured_framework: str | None
    iteration: Any
    run_id: str | None
    prepared: dict[str, Any]
    experiment_config: dict[str, Any]
    artifact_root: str | None = None


@dataclass
class RunOutcome:
    """Result returned by the generic run orchestrator."""

    run_name: str
    state: str
    model_logging: dict[str, Any] | None = None
    artifact_logging: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


@dataclass
class ExperimentOutcome:
    """Summary returned for one experiment definition."""

    experiment_key: str
    experiment_name: str
    state: str
    runs: list[RunOutcome] = field(default_factory=list)
    selection: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


@dataclass
class SuiteOutcome:
    """Top-level API result for an experiment-suite invocation."""

    state: str
    experiments: list[ExperimentOutcome] = field(default_factory=list)


DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.yaml")
