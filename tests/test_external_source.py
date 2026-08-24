"""External artifact, local path, and project-loader source tests."""

from mlops.model_registry.utils.external_source import resolve_external_source


def base(input_config):
    return {"source": {"type": "external", "source_id": "v1", "framework": "custom", "input": input_config}, "upload": {"serializer": "pickle"}}


def test_external_artifact_uri() -> None:
    assert resolve_external_source(base({"mode": "artifact_uri", "artifact_uri": "gs://b/m"})).artifact_uri == "gs://b/m"


def test_external_local_path(tmp_path) -> None:
    path = tmp_path / "model.pkl"
    path.write_bytes(b"model")
    assert resolve_external_source(base({"mode": "local_path", "local_path": str(path)})).local_path == str(path.resolve())


def test_external_python_loader() -> None:
    config = base({"mode": "python_loader", "loader": {"module": "tests.fixtures.generic_model", "function": "load_external_model", "kwargs": {"value": 7}}})
    assert resolve_external_source(config).model == {"trained_model": 7}
