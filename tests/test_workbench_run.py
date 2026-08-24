"""The optional Workbench check invokes component drivers symmetrically."""

from mlops import workbench_run


def test_workbench_check_calls_both_component_drivers(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(workbench_run.experiment_driver, "main", lambda argv: calls.append(("experiments", argv)) or 0)
    monkeypatch.setattr(workbench_run.model_registry_driver, "main", lambda: calls.append(("model_registry", None)) or 0)
    assert workbench_run.main() == 0
    assert calls == [("experiments", []), ("model_registry", None)]


def test_workbench_check_stops_before_registry_on_experiment_failure(monkeypatch) -> None:
    monkeypatch.setattr(workbench_run.experiment_driver, "main", lambda argv: 1)
    monkeypatch.setattr(
        workbench_run.model_registry_driver,
        "main",
        lambda: (_ for _ in ()).throw(AssertionError("registry driver must not execute")),
    )
    assert workbench_run.main() == 1
