# Vertex AI Experiments Configuration Guide

This document explains every option supported by `mlops/experiments/config.yaml` and how each value changes the experiment workflow.

The capability uses one YAML file to control:

- Python logging
- Vertex AI project and storage settings
- Parent experiment creation or reuse
- ExperimentRun naming, creation, start, and reuse
- Training-module selection
- Manual parameter and metric logging
- Vertex AI autologging
- Classification and time-series metric logging
- Native and fallback model logging
- Run comparison, ranking, champion marking, and manifest creation

## 1. Complete configuration example

```yaml
application_logging:
  level: INFO
  format: "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
  date_format: "%Y-%m-%d %H:%M:%S"

vertex_ai:
  project_id: ${GCP_PROJECT_ID}
  location: ${VERTEX_LOCATION:-us-central1}
  staging_bucket: ${VERTEX_STAGING_BUCKET}
  metadata_store_id: default

experiment:
  name: config-driven-model-experiment
  description: Config-driven model training and experiment tracking
  create_if_missing: true
  reuse_if_exists: true
  tensorboard_resource: null

run:
  name: model-training-run
  append_timestamp: true
  reuse_if_exists: false
  tensorboard_resource: null

training:
  module: my_project.training.train_model
  function: train
  arguments:
    test_size: 0.20
    random_state: 42

logging:
  autolog:
    enabled: false
    disable_after_training: true

  params: true
  metrics: true

  classification:
    enabled: true
    display_name: classification-metrics

  time_series:
    enabled: false

  model:
    enabled: true
    strategy: auto
    artifact_id: trained-model
    display_name: trained-model
    gcs_uri: null
    serializer: cloudpickle
    input_example_enabled: true

selection:
  enabled: true
  metric: accuracy
  direction: maximize
  top_n: 5
  include_time_series: false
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

## 2. Environment-variable expressions

String values can reference environment variables.

| Expression | Meaning |
|---|---|
| `${VARIABLE_NAME}` | The variable is required. Configuration loading fails if it is missing. |
| `${VARIABLE_NAME:-default-value}` | Use the environment value when present; otherwise use the supplied default. |

Example:

```yaml
vertex_ai:
  project_id: ${GCP_PROJECT_ID}
  location: ${VERTEX_LOCATION:-us-central1}
  staging_bucket: ${VERTEX_STAGING_BUCKET}
```

Before running:

```bash
export GCP_PROJECT_ID="my-gcp-project"
export VERTEX_LOCATION="us-central1"
export VERTEX_STAGING_BUCKET="gs://my-vertex-staging-bucket"
```

Environment expressions are resolved recursively, including values under `training.arguments`.

## 3. `application_logging`

Controls standard Python logging for the `mlops.experiments` logger hierarchy.

```yaml
application_logging:
  level: INFO
  format: "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
  date_format: "%Y-%m-%d %H:%M:%S"
```

| Property | Required | Default | Accepted values | Description |
|---|---:|---|---|---|
| `level` | No | `INFO` | `CRITICAL`, `ERROR`, `WARNING`, `INFO`, `DEBUG`, `NOTSET` | Minimum log severity. The YAML value takes precedence over `MLOPS_LOG_LEVEL`. |
| `format` | No | `%(asctime)s | %(levelname)s | %(name)s | %(message)s` | Any valid `logging.Formatter` pattern | Log-line layout. |
| `date_format` | No | `%Y-%m-%d %H:%M:%S` | Any valid Python datetime format | Timestamp layout. |

Recommended production setting:

```yaml
application_logging:
  level: INFO
```

Recommended troubleshooting setting:

```yaml
application_logging:
  level: DEBUG
```

The logger does not print the complete configuration or credential values.

## 4. `vertex_ai`

Controls Vertex AI initialization, Cloud Storage staging, and ML Metadata placement.

```yaml
vertex_ai:
  project_id: ${GCP_PROJECT_ID}
  location: ${VERTEX_LOCATION:-us-central1}
  staging_bucket: ${VERTEX_STAGING_BUCKET}
  metadata_store_id: default
```

| Property | Required | Default | Description |
|---|---:|---|---|
| `project_id` | Yes | None | GCP project in which experiments, runs, metadata artifacts, and related resources are created. It cannot be empty. |
| `location` | No | `us-central1` | Vertex AI region. Use the same region as the experiment, TensorBoard, metadata store, and intended Model Registry workflow. |
| `staging_bucket` | Yes | None | GCS bucket used by Vertex model logging and by the capability's fallback artifact and champion-manifest logic. It must start with `gs://`. |
| `metadata_store_id` | No | `default` | Vertex ML Metadata store used for ExperimentModel or fallback `system.Model` artifacts and executions. |

Example:

```yaml
vertex_ai:
  project_id: my-analytics-project
  location: us-east1
  staging_bucket: gs://my-analytics-vertex-staging
  metadata_store_id: default
```

The execution entry point passes these values to `aiplatform.init()`.

## 5. `experiment`

Controls the reusable parent Vertex AI Experiment.

```yaml
experiment:
  name: customer-churn-experiment
  description: Compare customer churn classification approaches
  create_if_missing: true
  reuse_if_exists: true
  tensorboard_resource: null
```

| Property | Required | Default | Description |
|---|---:|---|---|
| `name` | Yes | None | Stable experiment name. Normally one experiment represents one ML use case and contains many runs. |
| `description` | No | `null` | Human-readable purpose of the experiment. |
| `create_if_missing` | No | `true` | Allows creation when the experiment does not exist. |
| `reuse_if_exists` | No | `true` | Allows reuse when the experiment already exists. |
| `tensorboard_resource` | No | `null` | Full Vertex TensorBoard resource name used as the experiment's backing TensorBoard. Required for explicit time-series logging and recommended for predictable autologging behavior. |

### Experiment create/reuse behavior

| `create_if_missing` | `reuse_if_exists` | Behavior |
|---:|---:|---|
| `true` | `true` | Calls `Experiment.get_or_create()`. This is the recommended default. |
| `true` | `false` | Reuses nothing. If an experiment exists, execution fails; otherwise a new experiment is created. |
| `false` | `true` | Get-only behavior. Existing experiment is reused; missing experiment causes failure. |
| `false` | `false` | No useful operation is permitted. Existing and missing cases both fail. |

### TensorBoard values

Use a full resource name when needed:

```yaml
experiment:
  tensorboard_resource: projects/my-project/locations/us-central1/tensorboards/1234567890
```

Use `null` when no explicit resource is configured:

```yaml
experiment:
  tensorboard_resource: null
```

When both autologging and time-series logging are disabled and this field is `null`, the capability passes `False` to Vertex initialization to avoid implicit default TensorBoard creation.

If a different TensorBoard is already assigned to the experiment, the capability fails instead of silently replacing it.

## 6. `run`

Controls one training-attempt resource inside the parent experiment.

```yaml
run:
  name: xgboost-baseline
  append_timestamp: true
  reuse_if_exists: false
  tensorboard_resource: null
```

| Property | Required | Default | Description |
|---|---:|---|---|
| `name` | Yes | None | Base ExperimentRun name. It is normalized to lowercase and unsupported characters are replaced. |
| `append_timestamp` | No | `true` | Adds a UTC suffix such as `20260805-124500`, producing a unique run for every execution. |
| `reuse_if_exists` | No | `false` | Reuses an existing run when the generated name already exists. |
| `tensorboard_resource` | No | `null` | Optional run-level TensorBoard resource. This value is passed to `ExperimentRun.create()` and `aiplatform.start_run()`. |

Recommended configuration for normal training:

```yaml
run:
  name: churn-training
  append_timestamp: true
  reuse_if_exists: false
```

Recommended configuration for intentionally resuming one known run:

```yaml
run:
  name: churn-training-fixed-run
  append_timestamp: false
  reuse_if_exists: true
```

Be careful when reusing a run: parameter keys can be overwritten, and new metrics or artifacts are associated with the same run.

### Run lifecycle

The capability executes this lifecycle:

1. `ExperimentRun.get()` checks for an existing run.
2. `ExperimentRun.create()` creates a missing run.
3. `aiplatform.start_run(..., resume=True)` attaches that run to the active SDK session.
4. Training and enabled logging occur.
5. `aiplatform.end_run(state=COMPLETE)` closes a successful run.
6. On an exception, `aiplatform.end_run(state=FAILED)` is attempted.

## 7. `training`

Selects the project training function without changing the experiment framework.

```yaml
training:
  module: my_project.training.customer_churn
  function: train
  arguments:
    test_size: 0.20
    random_state: 42
    max_depth: 8
```

| Property | Required | Default | Description |
|---|---:|---|---|
| `module` | Yes | None | Importable Python module containing the training function. |
| `function` | No | `train` | Function name inside the configured module. |
| `arguments` | No | `{}` | Keyword arguments passed directly to the function. Nested YAML structures are supported. |

The module must be importable from the Python environment in which the command runs.

Example project layout:

```text
my_project/
├── __init__.py
└── training/
    ├── __init__.py
    └── customer_churn.py
```

Example training function:

```python
def train(test_size: float, random_state: int, max_depth: int):
    model = build_and_train_model(
        test_size=test_size,
        random_state=random_state,
        max_depth=max_depth,
    )

    return {
        "model": model,
        "params": {
            "test_size": test_size,
            "random_state": random_state,
            "max_depth": max_depth,
        },
        "metrics": {
            "accuracy": 0.92,
            "f1": 0.91,
        },
        "framework": "scikit-learn",
        "framework_version": "1.7.1",
    }
```

## 8. Training-function return contract

The configured training function must return a dictionary containing at least `model`.

```python
return {
    "model": trained_model,
    "params": {},
    "metrics": {},
    "classification_metrics": None,
    "time_series_metrics": [],
    "input_example": None,
    "framework": None,
    "framework_version": None,
}
```

| Key | Required | Expected type | Purpose |
|---|---:|---|---|
| `model` | Yes | Any trained model object | Passed to native or fallback model logging. |
| `params` | No | Mapping | Hyperparameters and run configuration. Nested mappings are flattened using dot notation. |
| `metrics` | No | Mapping | Final summary metrics. Nested mappings are flattened using dot notation. |
| `classification_metrics` | No | Mapping or `None` | Confusion matrix and/or ROC data for `log_classification_metrics()`. |
| `time_series_metrics` | No | List of mappings | Per-step or per-epoch metrics for TensorBoard-backed logging. |
| `input_example` | No | Framework-compatible sample | Optional input sample supplied to native `log_model()`. |
| `framework` | No | String | Framework identifier stored with the model, such as `scikit-learn`, `xgboost`, `tensorflow`, `lightgbm`, or `pytorch`. |
| `framework_version` | No | String | Explicit version. If omitted, the capability tries to discover it from the installed module. |

### Flattening behavior

Input:

```python
"params": {
    "model": {
        "max_depth": 8,
        "learning_rate": 0.05,
    },
    "dataset": {
        "version": "2026-08-05",
    },
}
```

Logged keys:

```text
model.max_depth = 8
model.learning_rate = 0.05
dataset.version = 2026-08-05
```

Boolean, path, NumPy scalar, and other common values are converted to Vertex-compatible scalar values.

## 9. `logging.autolog`

Controls Vertex AI framework autologging around only the configured training function.

```yaml
logging:
  autolog:
    enabled: true
    disable_after_training: true
```

| Property | Required | Default | Description |
|---|---:|---|---|
| `enabled` | No | `false` | Calls `aiplatform.autolog()` after the run is started and before training begins. |
| `disable_after_training` | No | `true` | Calls `aiplatform.autolog(disable=True)` immediately after training, before explicit result logging. |

Recommended setting:

```yaml
logging:
  autolog:
    enabled: true
    disable_after_training: true
```

Autologging and explicit logging can both remain enabled. Autologging captures framework-generated parameters and metrics, while explicit logging records the curated values returned by your training function.

Autologging does not replace:

- `classification_metrics`
- custom time-series values returned by the training function
- explicit trained-model logging
- unsupported-model fallback artifacts
- champion selection

The capability disables autologging during cleanup even when `disable_after_training` is `false`, preventing process-global autolog state from leaking into later jobs.

When autologging is enabled, use an explicit experiment TensorBoard resource according to your platform governance standard:

```yaml
experiment:
  tensorboard_resource: ${VERTEX_TENSORBOARD_RESOURCE}
```

## 10. `logging.params` and `logging.metrics`

```yaml
logging:
  params: true
  metrics: true
```

| Property | Default | Behavior |
|---|---|---|
| `params` | `true` | Calls `run.log_params()` when the training result contains parameters. |
| `metrics` | `true` | Calls `run.log_metrics()` when the training result contains final metrics. |

Example result:

```python
return {
    "model": model,
    "params": {
        "algorithm": "random_forest",
        "n_estimators": 300,
        "max_depth": 12,
    },
    "metrics": {
        "accuracy": 0.93,
        "f1": 0.92,
        "validation": {
            "loss": 0.18,
        },
    },
}
```

Resulting metric key:

```text
validation.loss = 0.18
```

Champion selection requires the selected metric to be present. Therefore, when `selection.enabled: true`, at least one of these must be enabled:

- `logging.metrics: true`
- `logging.autolog.enabled: true`

## 11. `logging.classification`

Controls confusion-matrix and ROC artifact logging.

```yaml
logging:
  classification:
    enabled: true
    display_name: churn-classification-metrics
```

| Property | Required | Default | Description |
|---|---:|---|---|
| `enabled` | No | `true` | Calls `run.log_classification_metrics()` when the training result includes classification data. |
| `display_name` | No | `classification-metrics` | Display name for the classification-metrics artifact. |

Confusion-matrix example:

```python
"classification_metrics": {
    "labels": ["not_churn", "churn"],
    "matrix": [
        [920, 30],
        [45, 305],
    ],
}
```

ROC example:

```python
"classification_metrics": {
    "labels": ["not_churn", "churn"],
    "fpr": [0.0, 0.08, 0.22, 1.0],
    "tpr": [0.0, 0.74, 0.91, 1.0],
    "threshold": [1.0, 0.75, 0.40, 0.0],
}
```

Combined example:

```python
"classification_metrics": {
    "labels": ["negative", "positive"],
    "matrix": [[90, 10], [7, 93]],
    "fpr": [0.0, 0.1, 1.0],
    "tpr": [0.0, 0.9, 1.0],
    "threshold": [1.0, 0.5, 0.0],
}
```

For regression or clustering use cases, either disable the feature or return `None`:

```yaml
logging:
  classification:
    enabled: false
```

## 12. `logging.time_series`

Controls per-step or per-epoch metric logging.

```yaml
logging:
  time_series:
    enabled: true
```

| Property | Default | Description |
|---|---|---|
| `enabled` | `false` | Iterates over `time_series_metrics` and calls `run.log_time_series_metrics()`. |

Training-result example:

```python
"time_series_metrics": [
    {
        "step": 1,
        "metrics": {
            "train_loss": 0.61,
            "validation_loss": 0.65,
        },
    },
    {
        "step": 2,
        "metrics": {
            "train_loss": 0.42,
            "validation_loss": 0.48,
        },
    },
]
```

Every `metrics` value is converted to `float` before logging.

Time-series logging requires a TensorBoard resource at either level:

```yaml
experiment:
  tensorboard_resource: projects/.../tensorboards/...
```

or:

```yaml
run:
  tensorboard_resource: projects/.../tensorboards/...
```

Configuration validation fails when time-series logging is enabled without either TensorBoard value.

## 13. `logging.model`

Controls trained-model logging and unsupported-flavor fallback behavior.

```yaml
logging:
  model:
    enabled: true
    strategy: auto
    artifact_id: trained-model
    display_name: trained-model
    gcs_uri: null
    serializer: cloudpickle
    input_example_enabled: true
```

| Property | Required | Default | Accepted values | Description |
|---|---:|---|---|---|
| `enabled` | No | `true` | Boolean | Enables or disables model logging. |
| `strategy` | No | `auto` | `auto`, `native`, `artifact` | Selects native model logging and fallback behavior. |
| `artifact_id` | No | `trained-model` | Vertex-compatible base identifier | Base artifact ID. A run-specific suffix is added to avoid collisions. |
| `display_name` | No | `trained-model` | String | Human-readable model artifact name. |
| `gcs_uri` | No | `null` | `gs://...` prefix or `null` | Optional model destination prefix. When null, the staging bucket is used. |
| `serializer` | No | `cloudpickle` | `cloudpickle`, `pickle`, `joblib` | Serializer used by artifact fallback. |
| `input_example_enabled` | No | `true` | Boolean | Supplies `input_example` to native `run.log_model()` when the training result includes it. |

### Model strategies

#### `strategy: native`

```yaml
logging:
  model:
    strategy: native
```

Behavior:

- Calls `ExperimentRun.log_model()`.
- Intended for documented native flavors such as scikit-learn, XGBoost, and TensorFlow.
- A native model rejection is treated as a failure.
- No generic fallback is attempted.

Use this when native flavor support is mandatory and unsupported models should fail fast.

#### `strategy: auto`

```yaml
logging:
  model:
    strategy: auto
```

Behavior:

1. Attempts `ExperimentRun.log_model()`.
2. If Vertex raises a model-support `ValueError`, serializes the model.
3. Uploads the serialized file to GCS.
4. Creates a Vertex ML Metadata `system.Model` artifact.
5. Creates a `system.ContainerExecution` lineage execution.
6. Associates the execution with the ExperimentRun.
7. Stores artifact metadata as run parameters for later comparison and registration.

This is the recommended strategy when the same capability must support both native and unsupported model flavors.

#### `strategy: artifact`

```yaml
logging:
  model:
    strategy: artifact
```

Behavior:

- Skips native `log_model()`.
- Always serializes the object and uses GCS plus ML Metadata lineage.

Use this for custom classes, unsupported frameworks, or when artifact serialization must be consistent across frameworks.

### Model destination

With no explicit `gcs_uri`:

```yaml
logging:
  model:
    gcs_uri: null
```

Fallback artifacts are written below:

```text
gs://<staging-bucket>/vertex-experiments/model-artifacts/<unique-artifact-id>/
```

With an explicit prefix:

```yaml
logging:
  model:
    gcs_uri: gs://my-model-artifacts/experiments/churn
```

Native model logging uses a run-specific child location when a prefix is configured. Artifact fallback creates its own unique child directory.

### Model metadata recorded on the run

The capability logs parameters similar to:

```text
model.logging_mode = native
model.framework = scikit-learn
model.framework_version = 1.7.1
model.artifact_resource_name = projects/.../artifacts/...
model.artifact_uri = gs://...
```

For fallback models:

```text
model.logging_mode = metadata_artifact
model.payload_format = cloudpickle
```

These values are used later when building the champion manifest.

## 14. `selection`

Controls experiment-run retrieval, metric ranking, champion marking, and Model Registry handoff metadata.

```yaml
selection:
  enabled: true
  metric: accuracy
  direction: maximize
  top_n: 5
  include_time_series: false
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

| Property | Required | Default | Description |
|---|---:|---|---|
| `enabled` | No | `false` | Runs comparison and champion selection after the current run completes. |
| `metric` | No | `accuracy` | Summary metric key returned by training or captured by autologging. Specify `accuracy`, not `metric.accuracy`; the capability adds the prefix. |
| `direction` | No | `maximize` | `maximize` for higher-is-better metrics; `minimize` for lower-is-better metrics. |
| `top_n` | No | `5` | Number of ranked runs retained and marked. Must be at least 1. |
| `include_time_series` | No | `false` | Requests time-series columns from `Experiment.get_data_frame()`. Leave false when ranking only summary metrics. |
| `completed_runs_only` | No | `true` | Excludes non-complete runs before ranking. |
| `mark_champion` | No | `true` | Writes champion/challenger stage and rank as run parameters. |
| `stage_param_key` | No | `selection.stage` | Parameter key used to store the stage because ExperimentRun has no dedicated tag API. |
| `champion_value` | No | `champion` | Value written to the winning run. |
| `challenger_value` | No | `challenger` | Value written to other ranked runs and a previously selected champion that is demoted. |
| `write_manifest` | No | `true` | Writes a JSON manifest containing the selected run and model artifact. |
| `manifest_uri` | No | `null` | Explicit GCS JSON path or GCS directory. Must start with `gs://`. |
| `refresh_attempts` | No | `3` | Number of DataFrame retrieval attempts after ending the run. Must be at least 1. |
| `refresh_delay_seconds` | No | `2` | Delay between attempts to handle eventual consistency. Cannot be negative. |
| `fail_on_error` | No | `false` | When true, comparison failure fails the full command; when false, training remains successful and the returned selection status contains the error. |

### Direction examples

Higher is better:

```yaml
selection:
  metric: accuracy
  direction: maximize
```

Common maximize metrics:

- accuracy
- precision
- recall
- F1
- ROC AUC
- R-squared

Lower is better:

```yaml
selection:
  metric: rmse
  direction: minimize
```

Common minimize metrics:

- loss
- log loss
- RMSE
- MAE
- MAPE

### DataFrame metric columns

The SDK DataFrame uses names such as:

```text
run_name
state
param.max_depth
param.selection.stage
metric.accuracy
metric.rmse
```

When configuration contains:

```yaml
selection:
  metric: accuracy
```

The capability ranks the DataFrame using:

```text
metric.accuracy
```

### Champion marking

Because ExperimentRun does not expose a native `tag_run()` API, the capability writes overwriteable parameters:

```text
selection.stage = champion
selection.rank = 1
selection.metric_name = accuracy
selection.metric_value = 0.93
selection.direction = maximize
selection.selected_at = <UTC timestamp>
```

Other top-ranked runs receive:

```text
selection.stage = challenger
selection.rank = 2
```

When a new champion is selected, an older champion is demoted to the configured challenger value.

### Champion manifest

When `manifest_uri` is null, the default location is:

```text
gs://<staging-bucket>/vertex-experiments/champions/<experiment-name>/champion.json
```

Explicit JSON file:

```yaml
selection:
  manifest_uri: gs://my-model-governance/champions/churn/champion.json
```

Directory prefix:

```yaml
selection:
  manifest_uri: gs://my-model-governance/champions/churn
```

The capability appends `/champion.json` when the configured value does not end in `.json`.

Example manifest:

```json
{
  "experiment_name": "customer-churn-experiment",
  "run_name": "xgboost-run-20260805-124500",
  "metric_name": "accuracy",
  "metric_value": 0.934,
  "direction": "maximize",
  "stage": "champion",
  "model": {
    "logging_mode": "native",
    "artifact_resource_name": "projects/.../metadataStores/default/artifacts/...",
    "artifact_uri": "gs://...",
    "framework": "xgboost",
    "framework_version": "3.0.2"
  }
}
```

The Model Registry capability can later read this manifest and use the selected artifact URI and run metadata.

## 15. Common configuration patterns

### A. Supported native scikit-learn model

```yaml
logging:
  autolog:
    enabled: false
    disable_after_training: true
  params: true
  metrics: true
  classification:
    enabled: true
    display_name: sklearn-classification
  time_series:
    enabled: false
  model:
    enabled: true
    strategy: native
    artifact_id: sklearn-model
    display_name: sklearn-model
    gcs_uri: null
    serializer: cloudpickle
    input_example_enabled: true
```

### B. Mixed supported and unsupported models

```yaml
logging:
  model:
    enabled: true
    strategy: auto
    artifact_id: trained-model
    display_name: trained-model
    gcs_uri: gs://my-model-artifacts/experiment-models
    serializer: cloudpickle
    input_example_enabled: true
```

Use this when different DS projects can return scikit-learn, TensorFlow, LightGBM, CatBoost, PyTorch, Statsmodels, Prophet, or custom Python objects.

### C. Always store a generic serialized artifact

```yaml
logging:
  model:
    enabled: true
    strategy: artifact
    artifact_id: custom-model
    display_name: custom-model
    gcs_uri: gs://my-model-artifacts/custom
    serializer: joblib
    input_example_enabled: false
```

### D. Autologging with an explicit TensorBoard

```yaml
experiment:
  tensorboard_resource: ${VERTEX_TENSORBOARD_RESOURCE}

logging:
  autolog:
    enabled: true
    disable_after_training: true
  params: true
  metrics: true
```

### E. Regression champion selection

```yaml
logging:
  classification:
    enabled: false

selection:
  enabled: true
  metric: rmse
  direction: minimize
  top_n: 3
```

### F. Train and log without selecting a champion

```yaml
selection:
  enabled: false
```

### G. Compare existing runs without retraining

Use the same `experiment`, `vertex_ai`, and `selection` sections, then execute:

```bash
python -m mlops.experiments.compare_runs \
  --config mlops/experiments/config.yaml
```

## 16. Running the capability

Install dependencies:

```bash
pip install -r requirements.txt
```

Execute training and experiment logging:

```bash
python -m mlops.experiments.experiment_run \
  --config mlops/experiments/config.yaml
```

Execute only run comparison and champion selection:

```bash
python -m mlops.experiments.compare_runs \
  --config mlops/experiments/config.yaml
```

Run the included supported-model example:

```bash
python -m mlops.experiments.examples.run_supported_model
```

Run the included autologging example:

```bash
export VERTEX_TENSORBOARD_RESOURCE="projects/<project>/locations/<region>/tensorboards/<id>"
python -m mlops.experiments.examples.run_autolog_model
```

Run the included unsupported-model fallback example:

```bash
python -m mlops.experiments.examples.run_unsupported_model
```

## 17. Validation rules and common errors

### `Required environment variable ... is not set`

Cause: A value uses `${NAME}` but the variable is missing.

Resolution:

```bash
export NAME="required-value"
```

or provide a default:

```yaml
value: ${NAME:-default-value}
```

### `vertex_ai.staging_bucket must start with 'gs://'`

Use a GCS URI, not a bucket name without the scheme:

```yaml
staging_bucket: gs://my-bucket
```

### Invalid model strategy

Accepted values:

```text
auto
native
artifact
```

### Invalid serializer

Accepted values:

```text
cloudpickle
pickle
joblib
```

### Time-series logging requires TensorBoard

When this is enabled:

```yaml
logging:
  time_series:
    enabled: true
```

Configure either:

```yaml
experiment:
  tensorboard_resource: projects/.../tensorboards/...
```

or:

```yaml
run:
  tensorboard_resource: projects/.../tensorboards/...
```

### Champion metric is missing

The selected metric must exist in `Experiment.get_data_frame()` as `metric.<name>`.

Check that:

- The training function returns the metric under `metrics`.
- `logging.metrics` is true, or autologging captures it.
- The configuration uses the original key, such as `accuracy`, not `metric.accuracy`.
- The run completed and experiment data has become visible.

### Native model logging fails

With:

```yaml
strategy: native
```

an unsupported model causes the run to fail. Change to:

```yaml
strategy: auto
```

or:

```yaml
strategy: artifact
```

### Experiment already exists but reuse is disabled

Change:

```yaml
experiment:
  reuse_if_exists: true
```

or use a new experiment name.

### Run already exists but reuse is disabled

Recommended normal setting:

```yaml
run:
  append_timestamp: true
  reuse_if_exists: false
```

For a fixed run name, either enable reuse or change the name.

## 18. Recommended production baseline

```yaml
application_logging:
  level: INFO

vertex_ai:
  project_id: ${GCP_PROJECT_ID}
  location: ${VERTEX_LOCATION:-us-central1}
  staging_bucket: ${VERTEX_STAGING_BUCKET}
  metadata_store_id: default

experiment:
  name: <stable-use-case-name>
  description: <business-and-model-purpose>
  create_if_missing: true
  reuse_if_exists: true
  tensorboard_resource: null

run:
  name: <training-run-base-name>
  append_timestamp: true
  reuse_if_exists: false
  tensorboard_resource: null

training:
  module: <project.training.module>
  function: train
  arguments: {}

logging:
  autolog:
    enabled: false
    disable_after_training: true
  params: true
  metrics: true
  classification:
    enabled: false
    display_name: classification-metrics
  time_series:
    enabled: false
  model:
    enabled: true
    strategy: auto
    artifact_id: trained-model
    display_name: trained-model
    gcs_uri: null
    serializer: cloudpickle
    input_example_enabled: true

selection:
  enabled: true
  metric: <business-approved-selection-metric>
  direction: maximize
  top_n: 5
  include_time_series: false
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

Use `direction: minimize` when the approved selection metric is an error or loss value.
