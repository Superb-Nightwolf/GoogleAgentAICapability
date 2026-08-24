"""SDK-surface tests for the production Vertex backend using a mocked module."""

from mlops.experiments.utils.vertex_experiment import VertexAIBackend


class FakeFrame:
    def to_dict(self, orient):
        assert orient == "records"
        return [{"run_name": "run-1", "metric.score": 1.0}]


class FakeExperiment:
    def __init__(self, experiment_name):
        self.experiment_name = experiment_name
        self.backing_tensorboard_resource_name = None

    @classmethod
    def get_or_create(cls, experiment_name, description=None):
        return cls(experiment_name)

    def get_data_frame(self, include_time_series=True):
        assert include_time_series is False
        return FakeFrame()


class FakeState:
    COMPLETE = "COMPLETE_ENUM"
    FAILED = "FAILED_ENUM"


class FakeSdk:
    Experiment = FakeExperiment

    class gapic:
        class Execution:
            State = FakeState

    def __init__(self):
        self.init_calls = []
        self.start_calls = []
        self.end_calls = []

    def init(self, **kwargs):
        self.init_calls.append(kwargs)

    def start_run(self, **kwargs):
        self.start_calls.append(kwargs)
        return object()

    def end_run(self, **kwargs):
        self.end_calls.append(kwargs)


def test_backend_uses_active_experiment_sdk_contract() -> None:
    sdk = FakeSdk()
    backend = VertexAIBackend()
    backend._aiplatform = sdk
    vertex_config = {
        "project_id": "project",
        "location": "us-central1",
        "staging_bucket": "gs://bucket",
    }
    backend.initialize(vertex_config)
    backend.get_or_create_experiment("experiment", {"reuse_if_exists": True, "create_if_missing": True})
    session = backend.start_run("experiment", "run-1", tensorboard="tensorboards/run")
    backend.end_run(session, "FAILED")
    assert sdk.init_calls[-1]["experiment"] == "experiment"
    assert sdk.init_calls[-1]["experiment_tensorboard"] is False
    assert sdk.start_calls == [
        {"run": "run-1", "resume": False, "tensorboard": "tensorboards/run"}
    ]
    assert sdk.end_calls == [{"state": "FAILED_ENUM"}]
    assert backend.list_runs("experiment")[0]["run_name"] == "run-1"
