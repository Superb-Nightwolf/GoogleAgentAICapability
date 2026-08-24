"""High-level SDK contract tests for external ML Metadata logging."""

from mlops.model_registry.utils.vertex_backend import VertexRegistryBackend


class FakeArtifactResource:
    resource_name = "metadata/artifacts/external"


class FakeArtifactApi:
    calls = []

    @classmethod
    def create(cls, **kwargs):
        cls.calls.append(kwargs)
        return FakeArtifactResource()


class FakeRegistrySdk:
    Artifact = FakeArtifactApi


class FakeExecution:
    create_time = "2026-08-24T10:37:29Z"


class FakeLiveExperimentRun:
    """Mimic an SDK run with an enum-like state and stable text getter."""

    name = "run-1"
    state = 3
    resource_name = "projects/p/locations/l/metadataStores/default/executions/run-1"

    def get_state(self):
        return "COMPLETE"

    def get_executions(self):
        return [FakeExecution()]

    def get_params(self):
        return {"selection.stage": "champion"}

    def get_metrics(self):
        return {"validation_rmse": 41.5}

    def get_experiment_models(self):
        return [object()]

    def get_artifacts(self):
        return []


class FakeExperimentRunApi:
    @classmethod
    def list(cls, experiment):
        assert experiment == "generic-regression-sklearn"
        return [FakeLiveExperimentRun()]


class FakeExperimentRegistrySdk:
    ExperimentRun = FakeExperimentRunApi


def test_external_artifact_uses_high_level_resource_id_contract() -> None:
    backend = VertexRegistryBackend()
    backend._sdk = FakeRegistrySdk()
    backend.create_external_model_artifact(
        "external-model-source",
        "gs://bucket/model.pkl",
        "system.Model",
        {"source_id": "source-v1"},
    )
    assert FakeArtifactApi.calls[-1] == {
        "resource_id": "external-model-source",
        "schema_title": "system.Model",
        "display_name": "external-model-source",
        "uri": "gs://bucket/model.pkl",
        "metadata": {"source_id": "source-v1"},
    }


def test_experiment_run_uses_stable_text_state_for_champion_selection() -> None:
    backend = VertexRegistryBackend()
    backend._sdk = FakeExperimentRegistrySdk()

    rows = backend.list_experiment_runs("generic-regression-sklearn")

    assert rows[0]["state"] == "COMPLETE"
    assert rows[0]["params"]["selection.stage"] == "champion"
