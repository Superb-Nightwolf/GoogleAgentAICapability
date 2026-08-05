# Config-driven Vertex AI Experiments capability

This package provides a function-based Vertex AI Experiments capability without custom manager classes.

For a property-by-property explanation of the YAML file, see [CONFIGURATION_GUIDE.md](CONFIGURATION_GUIDE.md).

```text
mlops/experiments/
├── config.py
├── config.yaml
├── experiment_run.py
├── experiment_autolog.py
├── compare_runs.py
├── experiment_comparison.py
├── vertex_experiment.py
├── vertex_experiment_run.py
├── types.py
├── utils/
│   ├── logger.py
│   ├── model_logging.py
│   ├── naming.py
│   ├── training_loader.py
│   └── values.py
└── examples/
    ├── configs/
    │   ├── supported_sklearn.yaml
    │   ├── supported_sklearn_autolog.yaml
    │   └── unsupported_lightgbm.yaml
    ├── training/
    │   ├── supported_sklearn.py
    │   └── unsupported_lightgbm.py
    ├── run_supported_model.py
    ├── run_autolog_model.py
    └── run_unsupported_model.py
```

## Cross-verified feature matrix

The following capabilities were checked against the current official Vertex AI Python SDK documentation.

| No. | Feature or capability | Implementation | Official API documentation | Comments |
|---:|---|---|---|---|
| 1 | Create or get experiment | `get_or_create_experiment()` calls `aiplatform.Experiment.get_or_create()` for the reusable parent experiment. | [Experiment Python API](https://docs.cloud.google.com/python/docs/reference/aiplatform/latest/google.cloud.aiplatform.Experiment) | One experiment can contain many runs and model artifacts. |
| 2 | Create experiment run | `create_experiment_run()` calls `aiplatform.ExperimentRun.create()`. | [ExperimentRun Python API](https://docs.cloud.google.com/python/docs/reference/aiplatform/latest/google.cloud.aiplatform.ExperimentRun) | Creates the persistent run resource explicitly. |
| 3 | Start or resume experiment run | `start_experiment_run()` calls `aiplatform.start_run(run=..., resume=True)`. | [Package `start_run()` API](https://docs.cloud.google.com/python/docs/reference/aiplatform/latest/google.cloud.aiplatform) | Attaches the explicitly created run to the current SDK session for autologging and package-level logging. |
| 4 | Enable or disable autologging | `enable_experiment_autologging()` calls `aiplatform.autolog()` and `disable_experiment_autologging()` calls `aiplatform.autolog(disable=True)`. | [Autolog experiment data](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/experiments/autolog-data) | Autologging captures supported framework parameters and metrics only. It does not replace explicit model or custom artifact logging. |
| 5 | Log model parameters | `log_training_result()` calls `run.log_params()`. | [ExperimentRun Python API](https://docs.cloud.google.com/python/docs/reference/aiplatform/latest/google.cloud.aiplatform.ExperimentRun) | Explicit logging preserves curated/custom values; duplicate keys are overwritten. |
| 6 | Log final model metrics | `log_training_result()` calls `run.log_metrics()`. | [Manual experiment data logging](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/experiments/log-data) | Explicit final metrics can complement automatically captured metrics. |
| 7 | Log trained model | `log_model()` first calls `run.log_model()`. Unsupported objects can fall back to GCS plus a Vertex ML Metadata `system.Model` artifact and associated execution. | [Log models to an experiment run](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/experiments/log-models-exp-run) | Native documented frameworks are scikit-learn, XGBoost, and TensorFlow. |
| 8 | Complete or fail experiment run | `end_experiment_run()` calls package-level `aiplatform.end_run(state=...)`. `update_experiment_run_state()` remains available for state changes. | [Create and manage experiment runs](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/experiments/create-manage-exp-run) | Successful runs end as COMPLETE and failed runs as FAILED. |
| 9 | Retrieve and compare runs | `get_experiment_runs_data_frame()` calls `Experiment.get_data_frame()`. `rank_experiment_runs()` sorts by `metric.<name>`. | [Compare and analyze runs](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/experiments/compare-analyze-runs) | Supports maximize/minimize objectives and optional time-series retrieval. |
| 10 | Select and mark champion | `select_champion_run()` ranks completed runs, marks the best as champion, and writes a champion manifest. | Uses supported experiment-run parameter and DataFrame APIs. | Vertex ExperimentRun has no native tag API, so stage is stored as an overwriteable run parameter. |
| 11 | Supply champion to Model Registry | `read_champion_manifest()` returns the winning run and model artifact reference. | [Log models to an experiment run](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/experiments/log-models-exp-run) | A later Model Registry capability can consume the manifest directly. |

## Main function flow

```python
config = load_config(config_path)
experiment = get_or_create_experiment(config)
created_run = create_experiment_run(config, experiment)
run = start_experiment_run(config, created_run)
autolog_active = enable_experiment_autologging(config)
training_result = execute_training(config["training"])
disable_experiment_autologging(config, active=autolog_active)
logged = log_training_result(config, run, training_result)
end_experiment_run(run, "COMPLETE")
selection = select_champion_run(config, experiment)
```

## Experiment API

The parent experiment function uses the official get-or-create method:

```python
experiment = aiplatform.Experiment.get_or_create(
    experiment_name=experiment_name,
    description=description,
    project=project_id,
    location=location,
)
```

## ExperimentRun API

Each training attempt is created independently:

```python
run = aiplatform.ExperimentRun.create(
    run_name=run_name,
    experiment=experiment,
    project=project_id,
    location=location,
)
```

After explicit creation, the same run is attached to the active SDK session:

```python
run = aiplatform.start_run(
    run=created_run.name,
    tensorboard=run_tensorboard,
    resume=True,
)
```

The run object is used for explicit data and model logging, while the package-level API closes the active session:

```python
run.log_params(params)
run.log_metrics(metrics)
run.log_classification_metrics(...)
run.log_time_series_metrics(...)
run.log_model(...)
aiplatform.end_run(state=...)
run.update_state(state=...)
```

## Config-controlled autologging

Autologging is disabled by default. Enable it only for training code that uses a supported framework:

```yaml
logging:
  autolog:
    enabled: true
    disable_after_training: true
```

The execution order is:

```python
aiplatform.start_run(run=run_name, resume=True)
aiplatform.autolog()
# configured training function executes here
aiplatform.autolog(disable=True)
aiplatform.end_run()
```

In this capability the run is started before autologging is enabled, so all automatically captured values are written to the explicitly created run. Autologging captures parameters and metrics for supported frameworks including Fastai, Gluon, Keras, LightGBM, PyTorch Lightning, scikit-learn, Spark, Statsmodels, and XGBoost. Classification artifacts, time-series values, custom summary values, and models continue through explicit logging.

`disable_after_training: true` is recommended because autologging changes process-global tracking behavior. Even when it is set to `false`, the capability disables autologging after the run ends so the state does not leak into later workloads.

Autologging requires the package extra included in `requirements.txt`:

```text
google-cloud-aiplatform[autologging]>=1.163.0,<2.0.0
```

When autologging is enabled, configure `experiment.tensorboard_resource` according to your platform standard. A null value allows the SDK to use its configured/default TensorBoard behavior; an explicit resource gives stronger cost and lifecycle control.

Run the dedicated autologging example with:

```bash
export VERTEX_TENSORBOARD_RESOURCE="projects/<project>/locations/<region>/tensorboards/<id>"
python -m mlops.experiments.examples.run_autolog_model
```

## Config-only model selection

The entry point does not import a fixed project model. YAML selects the training module and function:

```yaml
training:
  module: your_project.training.train_model
  function: train
  arguments:
    random_state: 42
```

The selected function returns a plain dictionary:

```python
return {
    "model": trained_model,
    "params": {"learning_rate": 0.05},
    "metrics": {"accuracy": 0.92},
    "classification_metrics": {
        "labels": ["negative", "positive"],
        "matrix": [[40, 2], [3, 55]],
    },
    "time_series_metrics": [
        {"step": 1, "metrics": {"loss": 0.50}},
        {"step": 2, "metrics": {"loss": 0.30}},
    ],
    "input_example": X_test.head(5),
    "framework": "lightgbm",
    "framework_version": "4.6.0",
}
```

## Supported model flavor test

The included scikit-learn test requires native `ExperimentRun.log_model()` behavior.

```bash
export GCP_PROJECT_ID="your-project"
export VERTEX_LOCATION="us-central1"
export VERTEX_STAGING_BUCKET="gs://your-bucket"

python -m mlops.experiments.experiment_run \
  --config mlops/experiments/examples/configs/supported_sklearn.yaml
```

Equivalent wrapper:

```bash
python -m mlops.experiments.examples.run_supported_model
```

## Unsupported model flavor test

The LightGBM example uses `strategy: auto`:

1. Attempt `ExperimentRun.log_model()`.
2. Catch the documented unsupported-model `ValueError`.
3. Serialize the model.
4. Upload the model to Cloud Storage.
5. Create a Vertex ML Metadata `system.Model` artifact.
6. Create a metadata execution and associate it with the ExperimentRun.

```bash
python -m mlops.experiments.experiment_run \
  --config mlops/experiments/examples/configs/unsupported_lightgbm.yaml
```

Equivalent wrapper:

```bash
python -m mlops.experiments.examples.run_unsupported_model
```

## Champion selection

Configure ranking entirely in YAML:

```yaml
selection:
  enabled: true
  metric: accuracy
  direction: maximize
  top_n: 5
  completed_runs_only: true

  mark_champion: true
  stage_param_key: selection.stage
  champion_value: champion
  challenger_value: challenger

  write_manifest: true
  manifest_uri: null
  refresh_attempts: 3
  refresh_delay_seconds: 2
  fail_on_error: false
```

For loss-like metrics:

```yaml
selection:
  metric: rmse
  direction: minimize
```

The Experiment DataFrame uses these SDK column conventions:

```text
run_name
state
param.<parameter_name>
metric.<metric_name>
time_series_metric.<metric_name>
```

The capability writes these selection parameters back to ranked runs:

```text
selection.stage = champion | challenger
selection.rank = 1, 2, 3, ...
selection.metric_name = accuracy
selection.metric_value = 0.94
selection.direction = maximize
selection.selected_at = <UTC timestamp>
```

Only one prior champion is retained: when a better run is selected, the old champion is overwritten as a challenger.

## Champion manifest for Model Registry

By default, champion metadata is stored at:

```text
gs://<staging-bucket>/vertex-experiments/champions/<experiment-name>/champion.json
```

Example payload:

```json
{
  "experiment_name": "config-driven-model-experiment",
  "run_name": "model-training-run-20260805-180000",
  "metric_name": "accuracy",
  "metric_value": 0.94,
  "direction": "maximize",
  "stage": "champion",
  "model": {
    "logging_mode": "native",
    "artifact_resource_name": "projects/.../artifacts/...",
    "artifact_uri": "gs://.../model",
    "framework": "scikit-learn",
    "framework_version": "1.7.1"
  }
}
```

A later Model Registry module can resolve the selected artifact with:

```python
from mlops.experiments.config import load_config
from mlops.experiments.experiment_comparison import read_champion_manifest

config = load_config("mlops/experiments/config.yaml")
champion = read_champion_manifest(config)
model_uri = champion["model"]["artifact_uri"]
```

## Compare and select without retraining

Run the comparison entry point against existing experiment runs:

```bash
python -m mlops.experiments.compare_runs \
  --config mlops/experiments/config.yaml
```

## Model logging strategies

```yaml
logging:
  model:
    strategy: auto
```

- `native`: use only `ExperimentRun.log_model()` for scikit-learn, XGBoost, or TensorFlow.
- `artifact`: always serialize to GCS and create a Vertex ML Metadata artifact.
- `auto`: attempt native logging and use metadata fallback only when the SDK rejects the model type.

## Docstrings and runtime logging

All capability functions include module and function docstrings. Python's standard `logging` module records configuration loading, Vertex initialization, run creation/start/end, autolog enable/disable, parameters, metrics, models, fallback lineage, run completion/failure, comparison, ranking, champion promotion/demotion, and manifest operations.

```yaml
application_logging:
  level: INFO
  format: "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
  date_format: "%Y-%m-%d %H:%M:%S"
```

## Installation and authentication

```bash
pip install -r requirements.txt
gcloud auth application-default login
gcloud services enable aiplatform.googleapis.com
```

The runtime identity needs Vertex AI, Vertex ML Metadata, and write access to the configured Cloud Storage bucket.

## Local tests

```bash
pip install -r test_requirements.txt
pytest -q
```

Local tests do not create real Google Cloud resources. Actual integration testing requires your project, credentials, API enablement, IAM permissions, metadata store, and staging bucket.
