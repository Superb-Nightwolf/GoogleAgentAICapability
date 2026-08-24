"""Catalog-driven base adapter for arbitrary data-science model packages.

No framework, use case, dataset, metric, candidate factor, or model function is
hardcoded here. Integration behavior is controlled by the experiment YAML and
``src/experiment_adapters/config.yaml``.
"""

from __future__ import annotations

from itertools import cycle, islice, product
from math import prod
from typing import Any

from src.experiment_adapters.config import (
    AdapterCatalogError,
    AdapterResultMappingError,
    import_callable,
    invoke_configured,
    load_integration,
    map_result_value,
    resolve_template,
    resolve_value,
)

_RESULT_FIELDS = (
    "model",
    "params",
    "metrics",
    "framework",
    "framework_version",
    "input_example",
    "classification_metrics",
    "time_series_metrics",
    "artifacts",
    "metadata",
)
_RESERVED_PREPARED_FIELDS = {
    "iteration",
    "candidate_index",
    "repetition",
    "candidate",
    "model_config",
    "integration",
    "integration_key",
    "environment",
    "run_id",
}


def validate_adapter_config(experiment_config: dict[str, Any]) -> None:
    """Validate catalog integration structure without invoking DS code.

    Args:
        experiment_config: Fully merged experiment definition selected for a
            normal training execution.

    Raises:
        AdapterCatalogError: If integration, preparation, invocation, mapping, or
            safeguard configuration is invalid.
    """

    _, integration, _ = load_integration(experiment_config)
    preparation = integration.get("preparation", {})
    if not isinstance(preparation, dict):
        raise AdapterCatalogError("integration preparation must be a mapping")
    strategy = preparation.get("strategy", "single")
    if strategy not in {"single", "grid", "records", "callable"}:
        raise AdapterCatalogError(f"unsupported preparation strategy '{strategy}'")
    if preparation.get("iterations_mode", "strict") not in {"strict", "limit", "repeat"}:
        raise AdapterCatalogError(
            f"unsupported preparation.iterations_mode '{preparation.get('iterations_mode')}'"
        )
    repeat_each = preparation.get("repeat_each", 1)
    if isinstance(repeat_each, bool) or not isinstance(repeat_each, int) or repeat_each < 1:
        raise AdapterCatalogError("preparation.repeat_each must be a positive integer")
    if strategy == "grid" and (
        not isinstance(preparation.get("parameters"), dict)
        or not preparation.get("parameters")
    ):
        raise AdapterCatalogError("grid preparation requires a non-empty parameters mapping")
    if strategy == "records" and "records" not in preparation:
        raise AdapterCatalogError("records preparation requires records")
    if strategy == "callable":
        prepare_callable = preparation.get("callable")
        if not isinstance(prepare_callable, str):
            raise AdapterCatalogError("callable preparation requires callable")
        import_callable(prepare_callable)
        if preparation.get("arguments") is not None and not isinstance(
            preparation.get("arguments"), dict
        ):
            raise AdapterCatalogError("preparation.arguments must be a mapping")
        if not isinstance(preparation.get("positional_arguments", []), list):
            raise AdapterCatalogError("preparation.positional_arguments must be a list")
    training = integration.get("training", {})
    if not isinstance(training, dict):
        raise AdapterCatalogError("integration training must be a mapping")
    training_callable = training.get("callable")
    if not isinstance(training_callable, str):
        raise AdapterCatalogError("integration training.callable must be configured")
    import_callable(training_callable)
    if training.get("arguments") is not None and not isinstance(training.get("arguments"), dict):
        raise AdapterCatalogError("integration training.arguments must be a mapping")
    if not isinstance(training.get("positional_arguments", []), list):
        raise AdapterCatalogError("integration training.positional_arguments must be a list")
    mapping = integration.get("result_mapping", {})
    if not isinstance(mapping, dict):
        raise AdapterCatalogError("integration result_mapping must be a mapping")
    unknown_fields = sorted(set(mapping) - set(_RESULT_FIELDS))
    if unknown_fields:
        raise AdapterCatalogError(
            f"unknown result_mapping field(s): {', '.join(unknown_fields)}"
        )
    for required_field in ("params", "metrics"):
        if required_field not in mapping:
            raise AdapterCatalogError(f"result_mapping.{required_field} must be configured")
    for field, specification in mapping.items():
        if isinstance(specification, str):
            continue
        if not isinstance(specification, dict) or not (
            "source" in specification or "value" in specification
        ):
            raise AdapterCatalogError(
                f"result_mapping.{field} requires source or value"
            )
    logging_config = integration.get("logging", {})
    if not isinstance(logging_config, dict):
        raise AdapterCatalogError("integration logging must be a mapping")
    safeguards = integration.get("safeguards", {})
    if not isinstance(safeguards, dict):
        raise AdapterCatalogError("integration safeguards must be a mapping")
    max_runs = safeguards.get("max_runs_per_experiment", 10000)
    if isinstance(max_runs, bool) or not isinstance(max_runs, int) or max_runs < 1:
        raise AdapterCatalogError("safeguards.max_runs_per_experiment must be a positive integer")


def _candidate_records(
    integration: dict[str, Any],
    model_config: dict[str, Any],
    experiment_config: dict[str, Any],
    environment: str,
    run_id: str | None,
) -> list[dict[str, Any]]:
    """Generate candidate dictionaries using one configured strategy."""

    preparation = integration.get("preparation", {})
    if not isinstance(preparation, dict):
        raise AdapterCatalogError("integration preparation must be a mapping")
    strategy = preparation.get("strategy", "single")
    context = {
        "integration": integration,
        "model_config": model_config,
        "experiment_config": experiment_config,
        "environment": environment,
        "run_id": run_id,
    }
    if strategy == "single":
        candidate = resolve_template(preparation.get("candidate", {}), context)
        if not isinstance(candidate, dict):
            raise AdapterCatalogError("single preparation candidate must resolve to a mapping")
        return [candidate]
    if strategy == "grid":
        parameters = preparation.get("parameters", {})
        if not isinstance(parameters, dict) or not parameters:
            raise AdapterCatalogError("grid preparation requires a non-empty parameters mapping")
        names: list[str] = []
        value_lists: list[list[Any]] = []
        for name, specification in parameters.items():
            values = resolve_value(specification, context, default_root="model_config")
            if not isinstance(values, list) or not values:
                raise AdapterCatalogError(
                    f"grid parameter '{name}' must resolve to a non-empty list"
                )
            names.append(str(name))
            value_lists.append(values)
        grid_size = prod(len(values) for values in value_lists)
        max_runs = integration.get("safeguards", {}).get("max_runs_per_experiment", 10000)
        if grid_size > max_runs:
            raise AdapterCatalogError(
                f"candidate grid size {grid_size} exceeds max_runs_per_experiment={max_runs}"
            )
        static = resolve_template(preparation.get("static", {}), context)
        if not isinstance(static, dict):
            raise AdapterCatalogError("grid preparation static values must resolve to a mapping")
        return [{**static, **dict(zip(names, combination))} for combination in product(*value_lists)]
    if strategy == "records":
        records = resolve_value(preparation.get("records"), context, default_root="model_config")
        if not isinstance(records, list) or any(not isinstance(item, dict) for item in records):
            raise AdapterCatalogError("records preparation must resolve to a list of mappings")
        return [deepcopy_record(item) for item in records]
    if strategy == "callable":
        callable_path = preparation.get("callable")
        if not isinstance(callable_path, str):
            raise AdapterCatalogError("callable preparation requires callable")
        records = invoke_configured(
            callable_path,
            preparation.get("arguments") or {},
            context,
            preparation.get("positional_arguments", []),
        )
        if not isinstance(records, list) or any(not isinstance(item, dict) for item in records):
            raise AdapterCatalogError("preparation callable must return a list of mappings")
        return [deepcopy_record(item) for item in records]
    raise AdapterCatalogError(f"unsupported preparation strategy '{strategy}'")


def deepcopy_record(value: dict[str, Any]) -> dict[str, Any]:
    """Return a recursively resolved-independent candidate dictionary."""

    from copy import deepcopy

    return deepcopy(value)


def _apply_iteration_policy(
    candidates: list[dict[str, Any]],
    integration: dict[str, Any],
    experiment_config: dict[str, Any],
) -> list[tuple[int, int, dict[str, Any]]]:
    """Apply repetition, target iteration, and maximum-run safeguards."""

    preparation = integration.get("preparation", {})
    repeat_each = preparation.get("repeat_each", 1)
    if isinstance(repeat_each, bool) or not isinstance(repeat_each, int) or repeat_each < 1:
        raise AdapterCatalogError("preparation.repeat_each must be a positive integer")
    repeated_count = len(candidates) * repeat_each
    if repeated_count == 0 and not preparation.get("allow_empty", False):
        raise AdapterCatalogError("candidate preparation returned no runs")
    target = experiment_config.get("iterations")
    mode = preparation.get("iterations_mode", "strict")
    final_count = repeated_count
    if target is not None:
        if isinstance(target, bool) or not isinstance(target, int) or target < 1:
            raise AdapterCatalogError("experiment iterations must be a positive integer")
        if mode == "strict" and target != repeated_count:
            raise AdapterCatalogError(
                f"iterations={target} does not match prepared candidate count {repeated_count}"
            )
        if mode == "limit":
            if target > repeated_count:
                raise AdapterCatalogError(
                    f"iterations={target} exceeds prepared candidate count {repeated_count}"
                )
            final_count = target
        elif mode == "repeat":
            if repeated_count == 0:
                raise AdapterCatalogError("cannot repeat an empty candidate set")
            final_count = target
        elif mode != "strict":
            raise AdapterCatalogError(f"unsupported preparation.iterations_mode '{mode}'")
    safeguards = integration.get("safeguards", {})
    max_runs = safeguards.get("max_runs_per_experiment", 10000)
    if isinstance(max_runs, bool) or not isinstance(max_runs, int) or max_runs < 1:
        raise AdapterCatalogError("safeguards.max_runs_per_experiment must be a positive integer")
    if final_count > max_runs:
        raise AdapterCatalogError(
            f"prepared run count {final_count} exceeds max_runs_per_experiment={max_runs}"
        )
    expanded_iterator = (
        (candidate_index, candidate)
        for candidate_index, candidate in enumerate(candidates, start=1)
        for _ in range(repeat_each)
    )
    if target is not None and mode == "limit":
        expanded = list(islice(expanded_iterator, target))
    elif target is not None and mode == "repeat":
        expanded = list(islice(cycle(expanded_iterator), target))
    else:
        expanded = list(expanded_iterator)
    occurrence: dict[int, int] = {}
    indexed: list[tuple[int, int, dict[str, Any]]] = []
    for candidate_index, candidate in expanded:
        occurrence[candidate_index] = occurrence.get(candidate_index, 0) + 1
        indexed.append((candidate_index, occurrence[candidate_index], candidate))
    return indexed


def prepare_runs(
    *,
    environment: str,
    experiment_config: dict[str, Any],
    run_id: str | None = None,
) -> list[dict[str, Any]]:
    """Prepare single or multiple runs from declarative integration configuration.

    Args:
        environment: Environment supplied by the generic experiment driver.
        experiment_config: Merged definition containing adapter catalog selection.
        run_id: Optional suite correlation identifier.

    Returns:
        Generic prepared dictionaries. Candidate scalar factors are promoted so
        run naming can reference them without adapter code changes.
    """

    integration_key, integration, model_config = load_integration(experiment_config)
    candidates = _candidate_records(
        integration,
        model_config,
        experiment_config,
        environment,
        run_id,
    )
    indexed_candidates = _apply_iteration_policy(candidates, integration, experiment_config)
    prepared_runs: list[dict[str, Any]] = []
    for index, (candidate_index, repetition, candidate) in enumerate(indexed_candidates, start=1):
        prepared: dict[str, Any] = {
            "iteration": index,
            "candidate_index": candidate_index,
            "repetition": repetition,
            "candidate": candidate,
            "model_config": model_config,
            "integration": integration,
            "integration_key": integration_key,
            "environment": environment,
            "run_id": run_id,
        }
        for key, value in candidate.items():
            if key not in _RESERVED_PREPARED_FIELDS and isinstance(value, (str, int, float, bool)):
                prepared[key] = value
        context = {
            "prepared": prepared,
            "candidate": candidate,
            "integration": integration,
            "model_config": model_config,
            "experiment_config": experiment_config,
        }
        prepared_fields = integration.get("prepared_fields", {})
        if not isinstance(prepared_fields, dict):
            raise AdapterCatalogError("integration prepared_fields must be a mapping")
        for key, specification in prepared_fields.items():
            if key in _RESERVED_PREPARED_FIELDS:
                raise AdapterCatalogError(f"prepared_fields cannot overwrite reserved field '{key}'")
            prepared[key] = resolve_template(specification, context)
        prepared_runs.append(prepared)
    return prepared_runs


def _mapped_result(raw_result: Any, prepared: dict[str, Any]) -> dict[str, Any]:
    """Translate model-native output into the generic TrainingResult dictionary."""

    integration = prepared["integration"]
    mapping = integration.get("result_mapping", {})
    if not isinstance(mapping, dict):
        raise AdapterResultMappingError("integration result_mapping must be a mapping")
    result: dict[str, Any] = {}
    for field in _RESULT_FIELDS:
        if field in mapping:
            result[field] = map_result_value(field, mapping[field], raw_result)
    result.setdefault("model", None)
    result.setdefault("params", {})
    result.setdefault("metrics", {})
    result.setdefault("framework", integration.get("framework"))
    result.setdefault("framework_version", None)
    result.setdefault("input_example", None)
    result.setdefault("classification_metrics", None)
    result.setdefault("time_series_metrics", [])
    result.setdefault("artifacts", [])
    result.setdefault("metadata", {})
    if not isinstance(result["params"], dict):
        raise AdapterResultMappingError("mapped params must be a mapping")
    if not isinstance(result["metrics"], dict):
        raise AdapterResultMappingError("mapped metrics must be a mapping")
    if result["metadata"] is None:
        result["metadata"] = {}
    if not isinstance(result["metadata"], dict):
        raise AdapterResultMappingError("mapped metadata must be a mapping")
    logging_config = integration.get("logging", {})
    if logging_config.get("include_candidate_params", True):
        prefix = str(logging_config.get("candidate_param_prefix", "candidate."))
        candidate_params = {
            f"{prefix}{key}": value
            for key, value in prepared["candidate"].items()
            if isinstance(value, (str, int, float, bool))
        }
        result["params"] = {**candidate_params, **result["params"]}
    static_params = logging_config.get("static_params", {})
    if not isinstance(static_params, dict):
        raise AdapterResultMappingError("logging.static_params must be a mapping")
    result["params"] = {
        **static_params,
        "adapter.integration_key": prepared["integration_key"],
        "model.flavor": integration.get("flavor", "unspecified"),
        **result["params"],
    }
    result["metadata"] = {
        "adapter": __name__,
        "integration_key": prepared["integration_key"],
        "catalog_path": integration["catalog_path"],
        "model_config_path": integration["model_config_path"],
        "model_flavor": integration.get("flavor"),
        "model_family": integration.get("model_family"),
        **result["metadata"],
    }
    return result


def train_run(prepared: dict[str, Any], *, write_outputs: bool = True) -> dict[str, Any]:
    """Invoke a configured DS callable and map its output for experiment logging.

    Args:
        prepared: Candidate prepared by this generic adapter.
        write_outputs: Whether data-science-owned production writes are permitted.

    Returns:
        Dictionary satisfying the generic TrainingResult contract.
    """

    if not isinstance(prepared, dict) or "integration" not in prepared:
        raise AdapterCatalogError("prepared run was not created by generic_adapter.prepare_runs")
    training = prepared["integration"].get("training", {})
    if not isinstance(training, dict):
        raise AdapterCatalogError("integration training must be a mapping")
    callable_path = training.get("callable")
    if not isinstance(callable_path, str):
        raise AdapterCatalogError("integration training.callable must be configured")
    context = {
        "prepared": prepared,
        "candidate": prepared["candidate"],
        "model_config": prepared["model_config"],
        "integration": prepared["integration"],
        "environment": prepared.get("environment"),
        "run_id": prepared.get("run_id"),
        "write_outputs": write_outputs,
    }
    raw_result = invoke_configured(
        callable_path,
        training.get("arguments") or {},
        context,
        training.get("positional_arguments", []),
    )
    return _mapped_result(raw_result, prepared)
