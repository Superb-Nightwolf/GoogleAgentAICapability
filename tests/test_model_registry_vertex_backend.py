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
