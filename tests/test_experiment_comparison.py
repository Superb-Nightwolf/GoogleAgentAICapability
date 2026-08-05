"""Tests for experiment-run ranking and champion configuration behavior."""

import pandas as pd
import pytest

from mlops.experiments.experiment_comparison import rank_experiment_runs


def test_rank_runs_maximizes_accuracy_and_filters_running_rows():
    """The highest COMPLETE accuracy should receive rank one."""
    dataframe = pd.DataFrame(
        [
            {
                "run_name": "run-a",
                "state": "COMPLETE",
                "metric.accuracy": 0.91,
            },
            {
                "run_name": "run-b",
                "state": "RUNNING",
                "metric.accuracy": 0.99,
            },
            {
                "run_name": "run-c",
                "state": "COMPLETE",
                "metric.accuracy": 0.94,
            },
        ]
    )

    ranked = rank_experiment_runs(
        dataframe,
        metric_name="accuracy",
        direction="maximize",
        top_n=5,
        completed_runs_only=True,
    )

    assert ranked["run_name"].tolist() == ["run-c", "run-a"]
    assert ranked["selection_rank"].tolist() == [1, 2]


def test_rank_runs_minimizes_rmse():
    """The lowest RMSE should receive rank one."""
    dataframe = pd.DataFrame(
        [
            {"run_name": "run-a", "state": "COMPLETE", "metric.rmse": 2.2},
            {"run_name": "run-b", "state": "COMPLETE", "metric.rmse": 1.8},
        ]
    )

    ranked = rank_experiment_runs(
        dataframe,
        metric_name="metric.rmse",
        direction="minimize",
        top_n=1,
    )

    assert ranked.iloc[0]["run_name"] == "run-b"
    assert ranked.iloc[0]["metric.rmse"] == pytest.approx(1.8)


def test_rank_runs_reports_available_metrics():
    """A missing configured metric should produce a useful error."""
    dataframe = pd.DataFrame(
        [{"run_name": "run-a", "state": "COMPLETE", "metric.f1": 0.9}]
    )

    with pytest.raises(ValueError, match="metric.accuracy"):
        rank_experiment_runs(dataframe, metric_name="accuracy")
