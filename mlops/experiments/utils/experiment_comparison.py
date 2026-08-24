"""Generic metric ranking and champion/challenger selection."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from mlops.experiments.utils.artifact_utils import join_artifact_uri, upload_file
from mlops.experiments.utils.vertex_experiment import ExperimentBackend


def _run_name(row: dict[str, Any]) -> str:
    """Read a run name from common Vertex dataframe column shapes."""

    for key in ("run_name", "experiment_run", "name"):
        if row.get(key):
            return str(row[key])
    raise ValueError("comparison row has no run name")


def _metric_value(row: dict[str, Any], metric: str) -> float | None:
    """Read a metric from nested or flattened Vertex dataframe output."""

    nested = row.get("metrics")
    value = nested.get(metric) if isinstance(nested, dict) else None
    for key in (metric, f"metric.{metric}", f"metrics.{metric}"):
        if value is None and key in row:
            value = row[key]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def rank_runs(
    rows: list[dict[str, Any]],
    metric: str,
    direction: str,
    *,
    top_n: int = 5,
    completed_only: bool = True,
) -> list[dict[str, Any]]:
    """Rank comparable run rows by one configured metric.

    Args:
        rows: Plain run records from Vertex or a test double.
        metric: Adapter-defined scalar metric name.
        direction: ``minimize`` or ``maximize``.
        top_n: Maximum number of rows returned.
        completed_only: Exclude rows whose state is present and non-complete.
    """

    if direction not in {"minimize", "maximize"}:
        raise ValueError("selection direction must be minimize or maximize")
    candidates = []
    for row in rows:
        state = str(row.get("state", row.get("run_state", "COMPLETE"))).upper()
        if completed_only and state not in {"COMPLETE", "COMPLETED", "SUCCEEDED"}:
            continue
        value = _metric_value(row, metric)
        if value is not None:
            candidates.append({**row, "run_name": _run_name(row), "selection_metric": metric, "selection_value": value})
    return sorted(candidates, key=lambda item: item["selection_value"], reverse=direction == "maximize")[:top_n]


def _write_manifest(manifest: dict[str, Any], uri: str) -> str:
    """Write a selection manifest to a local path or GCS URI."""

    import tempfile

    with tempfile.TemporaryDirectory(prefix="vertex-selection-") as temp_dir:
        path = Path(temp_dir) / "champion.json"
        path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        return upload_file(path, uri)


def select_champion(
    backend: ExperimentBackend,
    experiment_name: str,
    experiment_config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Retrieve, rank, mark, and optionally persist selected ExperimentRuns."""

    selection = experiment_config.get("selection", {})
    if not selection.get("enabled", False):
        return []
    metric = experiment_config.get("selection_metric", selection.get("metric"))
    direction = experiment_config.get("selection_direction", selection.get("direction"))
    ranked: list[dict[str, Any]] = []
    attempts = int(selection.get("refresh_attempts", 1))
    for attempt in range(attempts):
        ranked = rank_runs(
            backend.list_runs(experiment_name),
            metric,
            direction,
            top_n=int(selection.get("top_n", 5)),
            completed_only=bool(selection.get("completed_runs_only", True)),
        )
        if ranked or attempt == attempts - 1:
            break
        time.sleep(float(selection.get("refresh_delay_seconds", 0)))
    if selection.get("mark_champion", True):
        key = selection.get("stage_param_key", "selection.stage")
        for index, row in enumerate(ranked):
            value = selection.get("champion_value", "champion") if index == 0 else selection.get("challenger_value", "challenger")
            backend.mark_run(experiment_name, row["run_name"], {key: value})
            row["selection_stage"] = value
    if ranked and selection.get("write_manifest", True):
        manifest_uri = selection.get("manifest_uri")
        if not manifest_uri:
            root = experiment_config.get("artifacts", {}).get("root_uri")
            if root:
                manifest_uri = join_artifact_uri(
                    root,
                    experiment_config.get("artifacts", {}).get("champions_subdir", "champions"),
                    experiment_name,
                    "champion.json",
                )
        if manifest_uri:
            uri = _write_manifest(
                {"experiment_name": experiment_name, "metric": metric, "direction": direction, "ranked_runs": ranked},
                manifest_uri,
            )
            ranked[0]["manifest_uri"] = uri
    return ranked
