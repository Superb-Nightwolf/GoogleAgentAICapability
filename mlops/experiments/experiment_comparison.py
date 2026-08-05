"""Experiment-run retrieval, ranking, and champion selection functions."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import pandas as pd

from mlops.experiments.config import CapabilityConfig
from mlops.experiments.utils.logger import get_logger

_LOGGER = get_logger(__name__)


def get_experiment_runs_data_frame(
    experiment: Any,
    *,
    include_time_series: bool = False,
) -> pd.DataFrame:
    """Retrieve parameters and metrics for every run in an experiment.

    This function uses the official ``Experiment.get_data_frame()`` API. The
    returned SDK DataFrame contains standard columns such as ``run_name``,
    ``state``, ``param.<name>``, and ``metric.<name>``.

    Args:
        experiment: ``aiplatform.Experiment`` SDK object.
        include_time_series: Whether the SDK should include latest time-series
            values. Keeping this disabled reduces quota calls for large
            experiments.

    Returns:
        A pandas DataFrame containing experiment-run data.

    Raises:
        ValueError: If the SDK cannot retrieve one or more experiment rows.
        ImportError: If pandas is unavailable to the Vertex AI SDK.
    """
    _LOGGER.info(
        "event=experiment_runs_retrieval_started experiment=%s "
        "include_time_series=%s",
        getattr(experiment, "name", "unknown"),
        include_time_series,
    )
    dataframe = experiment.get_data_frame(
        include_time_series=include_time_series
    )
    _LOGGER.info(
        "event=experiment_runs_retrieval_completed experiment=%s rows=%d "
        "columns=%d",
        getattr(experiment, "name", "unknown"),
        len(dataframe.index),
        len(dataframe.columns),
    )
    return dataframe


def _metric_column(metric_name: str) -> str:
    """Return the SDK DataFrame column name for a summary metric."""
    normalized = str(metric_name).strip()
    if normalized.startswith("metric."):
        return normalized
    return f"metric.{normalized}"


def _is_complete_state(value: Any) -> bool:
    """Return whether a DataFrame state value represents COMPLETE."""
    text = str(value).strip().upper()
    return text == "COMPLETE" or text.endswith(".COMPLETE") or text.endswith(
        "_COMPLETE"
    )


def rank_experiment_runs(
    dataframe: pd.DataFrame,
    *,
    metric_name: str,
    direction: str = "maximize",
    top_n: Optional[int] = None,
    completed_runs_only: bool = True,
) -> pd.DataFrame:
    """Sort experiment runs by a selected summary metric.

    Args:
        dataframe: DataFrame returned by ``Experiment.get_data_frame()``.
        metric_name: Metric key, with or without the SDK ``metric.`` prefix.
        direction: ``maximize`` for metrics such as accuracy/F1, or ``minimize``
            for metrics such as loss/RMSE/MAE.
        top_n: Optional maximum number of ranked rows to return.
        completed_runs_only: Whether to exclude non-COMPLETE runs.

    Returns:
        A copied and sorted DataFrame containing a one-based
        ``selection_rank`` column.

    Raises:
        ValueError: If the direction, required columns, completed-run filter,
            or numeric metric values are invalid.
    """
    normalized_direction = str(direction).strip().lower()
    if normalized_direction not in {"maximize", "minimize"}:
        raise ValueError("direction must be either 'maximize' or 'minimize'.")
    if top_n is not None and top_n < 1:
        raise ValueError("top_n must be at least 1 when supplied.")
    if "run_name" not in dataframe.columns:
        raise ValueError("Experiment DataFrame is missing required 'run_name'.")

    metric_column = _metric_column(metric_name)
    if metric_column not in dataframe.columns:
        available_metrics = sorted(
            str(column)
            for column in dataframe.columns
            if str(column).startswith("metric.")
        )
        raise ValueError(
            f"Selection metric column '{metric_column}' was not found. "
            f"Available metric columns: {available_metrics or 'none'}."
        )

    ranked = dataframe.copy()
    if completed_runs_only and "state" in ranked.columns:
        ranked = ranked[ranked["state"].map(_is_complete_state)]
        if ranked.empty:
            raise ValueError("No COMPLETE experiment runs are available.")

    ranked[metric_column] = pd.to_numeric(
        ranked[metric_column], errors="coerce"
    )
    ranked = ranked.dropna(subset=[metric_column])
    if ranked.empty:
        raise ValueError(
            f"No numeric values are available for '{metric_column}'."
        )

    ranked = ranked.sort_values(
        by=[metric_column, "run_name"],
        ascending=[normalized_direction == "minimize", True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranked.insert(0, "selection_rank", range(1, len(ranked.index) + 1))

    if top_n is not None:
        ranked = ranked.head(top_n).copy()

    _LOGGER.info(
        "event=experiment_runs_ranked metric=%s direction=%s rows=%d champion=%s",
        metric_column,
        normalized_direction,
        len(ranked.index),
        ranked.iloc[0]["run_name"],
    )
    return ranked


def _python_value(value: Any) -> Any:
    """Convert pandas and NumPy scalar values to JSON-safe Python values."""
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    return value


def _split_gcs_uri(uri: str) -> Tuple[str, str]:
    """Split a GCS URI into bucket and object path."""
    if not str(uri).startswith("gs://"):
        raise ValueError(f"Expected a gs:// URI, received: {uri}")
    without_scheme = str(uri)[5:]
    bucket_name, separator, object_name = without_scheme.partition("/")
    if not bucket_name:
        raise ValueError(f"Invalid GCS URI: {uri}")
    return bucket_name, object_name if separator else ""


def _champion_manifest_uri(config: CapabilityConfig) -> str:
    """Resolve the configured or default champion-manifest URI."""
    selection_cfg = config["selection"]
    configured = selection_cfg.get("manifest_uri")
    if configured:
        configured = str(configured).rstrip("/")
        if configured.endswith(".json"):
            return configured
        return f"{configured}/champion.json"

    bucket = config["vertex_ai"]["staging_bucket"].rstrip("/")
    experiment_name = config["experiment"]["name"]
    return (
        f"{bucket}/vertex-experiments/champions/"
        f"{experiment_name}/champion.json"
    )


def _write_json_to_gcs(
    config: CapabilityConfig,
    uri: str,
    payload: Mapping[str, Any],
) -> None:
    """Write a JSON payload to Cloud Storage."""
    from google.cloud import storage

    bucket_name, object_name = _split_gcs_uri(uri)
    if not object_name:
        raise ValueError("Champion manifest URI must include an object name.")
    client = storage.Client(project=config["vertex_ai"]["project_id"])
    client.bucket(bucket_name).blob(object_name).upload_from_string(
        json.dumps(payload, indent=2, sort_keys=True, default=str),
        content_type="application/json",
    )
    _LOGGER.info("event=champion_manifest_written uri=%s", uri)


def read_champion_manifest(config: CapabilityConfig) -> Dict[str, Any]:
    """Read the champion manifest for later Model Registry processing.

    Args:
        config: Validated capability configuration.

    Returns:
        Parsed champion-manifest dictionary.

    Raises:
        google.api_core.exceptions.NotFound: If no manifest has been written.
        ValueError: If the configured manifest URI is invalid.
        json.JSONDecodeError: If the stored payload is invalid JSON.
    """
    from google.cloud import storage

    uri = _champion_manifest_uri(config)
    bucket_name, object_name = _split_gcs_uri(uri)
    client = storage.Client(project=config["vertex_ai"]["project_id"])
    payload = client.bucket(bucket_name).blob(object_name).download_as_text()
    result = json.loads(payload)
    _LOGGER.info(
        "event=champion_manifest_read uri=%s run=%s",
        uri,
        result.get("run_name"),
    )
    return result


def _run_model_reference(run: Any) -> Dict[str, Optional[str]]:
    """Retrieve the model artifact reference associated with a run."""
    params = dict(run.get_params() or {})
    resource_name = params.get("model.artifact_resource_name")
    uri = params.get("model.artifact_uri")
    mode = params.get("model.logging_mode")
    framework = params.get("model.framework")
    framework_version = params.get("model.framework_version")

    if not resource_name or not uri:
        try:
            experiment_models = list(run.get_experiment_models() or [])
        except Exception:
            experiment_models = []
        if experiment_models:
            artifact = experiment_models[-1]
            resource_name = resource_name or str(
                getattr(artifact, "resource_name", None)
                or getattr(artifact, "name", artifact)
            )
            uri = uri or getattr(artifact, "uri", None)
            mode = mode or "native"

    if not resource_name or not uri:
        try:
            artifacts: Iterable[Any] = run.get_artifacts() or []
        except Exception:
            artifacts = []
        for artifact in reversed(list(artifacts)):
            schema_title = str(getattr(artifact, "schema_title", ""))
            if schema_title.endswith("Model") or schema_title == "system.Model":
                resource_name = resource_name or str(
                    getattr(artifact, "resource_name", None)
                    or getattr(artifact, "name", artifact)
                )
                uri = uri or getattr(artifact, "uri", None)
                mode = mode or "metadata_artifact"
                break

    return {
        "logging_mode": str(mode) if mode is not None else None,
        "artifact_resource_name": (
            str(resource_name) if resource_name is not None else None
        ),
        "artifact_uri": str(uri) if uri is not None else None,
        "framework": str(framework) if framework is not None else None,
        "framework_version": (
            str(framework_version) if framework_version is not None else None
        ),
    }


def _list_runs(config: CapabilityConfig, experiment: Any) -> Dict[str, Any]:
    """List experiment runs and return them keyed by run name."""
    from google.cloud import aiplatform

    vertex_cfg = config["vertex_ai"]
    runs = aiplatform.ExperimentRun.list(
        experiment=experiment,
        project=vertex_cfg["project_id"],
        location=vertex_cfg["location"],
    )
    return {str(run.name): run for run in runs}


def _mark_ranked_runs(
    config: CapabilityConfig,
    experiment: Any,
    ranked: pd.DataFrame,
    *,
    metric_column: str,
    selected_at: str,
) -> Any:
    """Mark the winning run as champion and remaining top runs as challengers.

    Vertex AI ExperimentRun does not expose a native tag/label method. This
    capability therefore records the stage and rank as overwriteable run
    parameters, which are visible in Experiments and retrievable through
    ``get_params()`` and ``get_data_frame()``.
    """
    selection_cfg = config["selection"]
    stage_key = selection_cfg["stage_param_key"]
    champion_value = selection_cfg["champion_value"]
    challenger_value = selection_cfg["challenger_value"]
    runs_by_name = _list_runs(config, experiment)
    champion_name = str(ranked.iloc[0]["run_name"])

    for name, candidate_run in runs_by_name.items():
        params = dict(candidate_run.get_params() or {})
        if params.get(stage_key) == champion_value and name != champion_name:
            candidate_run.log_params(
                {
                    stage_key: challenger_value,
                    "selection.demoted_at": selected_at,
                }
            )
            _LOGGER.info(
                "event=previous_champion_demoted run=%s stage=%s",
                name,
                challenger_value,
            )

    for _, row in ranked.iterrows():
        run_name = str(row["run_name"])
        candidate_run = runs_by_name.get(run_name)
        if candidate_run is None:
            raise ValueError(
                f"Ranked run '{run_name}' could not be retrieved through "
                "ExperimentRun.list()."
            )
        rank = int(row["selection_rank"])
        stage = champion_value if rank == 1 else challenger_value
        candidate_run.log_params(
            {
                stage_key: stage,
                "selection.rank": rank,
                "selection.metric_name": metric_column.removeprefix(
                    "metric."
                ),
                "selection.metric_value": float(row[metric_column]),
                "selection.direction": selection_cfg["direction"],
                "selection.selected_at": selected_at,
            }
        )
        _LOGGER.info(
            "event=experiment_run_selection_marked run=%s rank=%d stage=%s "
            "metric=%s value=%s",
            run_name,
            rank,
            stage,
            metric_column,
            row[metric_column],
        )

    return runs_by_name[champion_name]


def _top_runs_payload(
    ranked: pd.DataFrame,
    *,
    metric_column: str,
) -> List[Dict[str, Any]]:
    """Convert ranked DataFrame rows into a compact JSON-safe list."""
    output: List[Dict[str, Any]] = []
    for _, row in ranked.iterrows():
        output.append(
            {
                "rank": int(row["selection_rank"]),
                "run_name": str(row["run_name"]),
                "state": (
                    str(row["state"]) if "state" in ranked.columns else None
                ),
                "metric_value": float(row[metric_column]),
            }
        )
    return output


def select_champion_run(
    config: CapabilityConfig,
    experiment: Any,
) -> Dict[str, Any]:
    """Compare runs, sort by metric, and designate the champion model run.

    The function retrieves the experiment DataFrame, ranks eligible runs,
    writes champion/challenger parameters, and optionally writes a GCS manifest
    containing the champion run and model artifact reference for a later Model
    Registry capability.

    Args:
        config: Validated capability configuration.
        experiment: Parent ``aiplatform.Experiment`` SDK object.

    Returns:
        A dictionary containing the champion, ranked top runs, model reference,
        and champion manifest URI.

    Raises:
        ValueError: If no eligible run or configured metric is available.
        google.api_core.exceptions.GoogleAPICallError: If Vertex AI or Cloud
            Storage operations fail.
    """
    selection_cfg = config["selection"]
    if not selection_cfg["enabled"]:
        return {"enabled": False}

    metric_column = _metric_column(selection_cfg["metric"])
    dataframe: Optional[pd.DataFrame] = None
    last_error: Optional[Exception] = None

    for attempt in range(1, selection_cfg["refresh_attempts"] + 1):
        try:
            dataframe = get_experiment_runs_data_frame(
                experiment,
                include_time_series=selection_cfg["include_time_series"],
            )
            ranked = rank_experiment_runs(
                dataframe,
                metric_name=selection_cfg["metric"],
                direction=selection_cfg["direction"],
                top_n=selection_cfg["top_n"],
                completed_runs_only=selection_cfg["completed_runs_only"],
            )
            break
        except ValueError as exc:
            last_error = exc
            if attempt >= selection_cfg["refresh_attempts"]:
                raise
            _LOGGER.warning(
                "event=champion_selection_retry attempt=%d max_attempts=%d "
                "error=%s",
                attempt,
                selection_cfg["refresh_attempts"],
                exc,
            )
            time.sleep(selection_cfg["refresh_delay_seconds"])
    else:
        raise ValueError("Champion selection failed.") from last_error

    selected_at = datetime.now(timezone.utc).isoformat()
    if selection_cfg["mark_champion"]:
        champion_run = _mark_ranked_runs(
            config,
            experiment,
            ranked,
            metric_column=metric_column,
            selected_at=selected_at,
        )
    else:
        from google.cloud import aiplatform

        vertex_cfg = config["vertex_ai"]
        champion_run = aiplatform.ExperimentRun.get(
            run_name=str(ranked.iloc[0]["run_name"]),
            experiment=experiment,
            project=vertex_cfg["project_id"],
            location=vertex_cfg["location"],
        )
        if champion_run is None:
            raise ValueError("The selected champion run could not be retrieved.")

    champion_name = str(ranked.iloc[0]["run_name"])
    champion_metric = float(ranked.iloc[0][metric_column])
    model_reference = _run_model_reference(champion_run)
    manifest_uri = _champion_manifest_uri(config)
    result: Dict[str, Any] = {
        "enabled": True,
        "experiment_name": str(getattr(experiment, "name", "unknown")),
        "run_name": champion_name,
        "run_resource_name": str(
            getattr(champion_run, "resource_name", champion_name)
        ),
        "metric_name": metric_column.removeprefix("metric."),
        "metric_column": metric_column,
        "metric_value": champion_metric,
        "direction": selection_cfg["direction"],
        "selected_at": selected_at,
        "stage_param_key": selection_cfg["stage_param_key"],
        "stage": selection_cfg["champion_value"],
        "model": model_reference,
        "top_runs": _top_runs_payload(ranked, metric_column=metric_column),
        "manifest_uri": manifest_uri if selection_cfg["write_manifest"] else None,
    }

    if selection_cfg["write_manifest"]:
        _write_json_to_gcs(config, manifest_uri, result)

    _LOGGER.info(
        "event=champion_selected experiment=%s run=%s metric=%s value=%s "
        "model_uri=%s",
        result["experiment_name"],
        champion_name,
        result["metric_name"],
        champion_metric,
        model_reference.get("artifact_uri"),
    )
    return result
