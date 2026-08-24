"""Tests for generic minimize/maximize selection behavior."""

from mlops.experiments.utils.experiment_comparison import rank_runs, select_champion


RUNS = [
    {"run_name": "a", "state": "COMPLETE", "metrics": {"score": 0.4}},
    {"run_name": "b", "state": "COMPLETE", "metrics": {"score": 0.9}},
    {"run_name": "failed", "state": "FAILED", "metrics": {"score": 1.0}},
]


def test_minimize_ranking() -> None:
    assert [row["run_name"] for row in rank_runs(RUNS, "score", "minimize")] == ["a", "b"]


def test_maximize_ranking() -> None:
    assert [row["run_name"] for row in rank_runs(RUNS, "score", "maximize")] == ["b", "a"]


def test_champion_and_challenger_are_marked(fake_backend) -> None:
    fake_backend.rows = RUNS
    config = {
        "selection_metric": "score",
        "selection_direction": "maximize",
        "selection": {
            "enabled": True,
            "top_n": 2,
            "completed_runs_only": True,
            "mark_champion": True,
            "write_manifest": False,
        },
    }
    ranked = select_champion(fake_backend, "experiment", config)
    assert ranked[0]["run_name"] == "b"
    assert fake_backend.marked == [
        ("b", {"selection.stage": "champion"}),
        ("a", {"selection.stage": "challenger"}),
    ]

