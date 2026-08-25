# Vertex AI Experiments — Data Scientist Guide

## What you normally edit

A data scientist normally changes only three files:

1. `src/data_science_models/<model>/config.yaml` for training values.
2. `src/experiment_adapters/config.yaml` to point at the training function.
3. `mlops/experiments/config/config.yaml` to choose run count, metric, and logging.

The MLOps Python handles Vertex lifecycle, naming, errors, lineage, comparison,
and safety defaults automatically.

## Fastest start

Copy an existing model folder and integration, then add:

```yaml
models:
  my_model:
    enabled: true
    mandatory:
      experiment_name: my-model-experiment
      integration: my_model
      framework: sklearn
      selection_metric: validation_rmse
    optional:
      run_count: 2
      metric_goal: minimize
      model_logging: native
```

Run:

```bash
python -m mlops.experiments.experiment_driver
```

No environment exports are required for the shipped environment. The default
project is `p-636-np-udp-adt-ds-operations`, the staging bucket is
`gs://gcp-gcs-636-np-udp-adt-ds-operations-staging-bucket`, and Experiment
artifacts are written below `mlops/experiments` in that bucket. The environment
variables in `config/config.yaml` remain optional overrides.

## Experiments config in plain language

- `project_id` and `staging_bucket`: where Vertex stores tracking/model data;
  both have ready-to-run defaults in the shipped YAML.
- `location`: Vertex region.
- `use_tensorboard`: keep `false` for normal parameters/scalar metrics/model
  logging. Set `true` only when hosted TensorBoard time-series tracking is
  intentionally required. Vertex otherwise creates/links its default hosted
  TensorBoard when this setting is omitted.
- `environment`: text such as dev/test/prod added to run metadata.
- `stop_on_error`: whether the next model should run after one model fails.
- `stop_on_run_error`: whether later candidates should run after one candidate fails.
- `max_models` and `max_total_runs`: protection against accidental large jobs.
- `artifact_location`: where unsupported model files and best-run files go. The
  default is `gs://gcp-gcs-636-np-udp-adt-ds-operations-staging-bucket/mlops/experiments`.
- `write_model_outputs`: forwarded to DS training code.
- `log_level`: application logging detail.

For each model:

- `experiment_name`: name visible in Vertex AI Experiments.
- `integration`: connection defined in the adapter config.
- `framework`: sklearn, xgboost, tensorflow, lightgbm, or another returned label.
- `selection_metric`: returned metric used to choose the best run.
- `run_count`: requested total runs.
- `metric_goal`: `minimize` or `maximize`.
- `model_logging`: `native`, `artifact`, `auto`, or `none`.
- `run_name_fields`: values that make every run name unique.
- `training_changes`: temporary overrides of the DS model YAML.
- `integration_changes`: advanced temporary adapter overrides.

Stable SDK settings such as retry timing, Metadata schema, TensorBoard resource
names, serializer defaults, stage keys, refresh behavior, and resource naming
are not shown to DS users. The simple `use_tensorboard` safety flag is exposed
because the Vertex SDK must receive an explicit `false` to avoid creating its
default hosted TensorBoard.

## Adapter config in plain language

For each integration provide:

- `model_config`: DS YAML path.
- `training_function`: existing function in `module:function` form.
- `framework`: returned framework name.
- `candidate_strategy`: `single`, `grid`, or `records`.
- `run_count_rule`: `strict`, `limit`, or `repeat`.
- `candidate_values`: candidate name mapped to a list inside DS YAML.
- `output_fields`: only needed when the DS function uses different return names.

The default DS function receives:

```python
train_candidate(candidate, model_config, write_outputs)
```

It returns a mapping whose normal names are:

```python
{
    "estimator": trained_model,
    "training_parameters": {...},
    "evaluation_metrics": {...},
    "framework_name": "sklearn",
}
```

Different signatures and return fields remain possible through advanced
integration overrides, but common models need no platform details.

## Candidate strategies and repeated runs

- `single`: one fixed candidate.
- `grid`: every combination of configured candidate lists.
- `records`: exact candidate records without a Cartesian product.
- Advanced `callable`: a project function prepares data-dependent candidates.

Run-count rules:

- `strict`: `run_count` must equal the candidate count.
- `limit`: take the first N candidates.
- `repeat`: repeat/cycle candidates until N runs are created.

For 100 executions of one sklearn value:

```yaml
# DS model config
alpha_candidates: [1.0]

# Experiments model config
run_count: 100
integration_changes:
  preparation:
    iterations_mode: repeat
```

Include `iteration` in `run_name_fields`.

## Model logging choices

- `native`: best for sklearn, XGBoost, and TensorFlow supported objects.
- `artifact`: use for LightGBM/custom frameworks; creates an associated
  `system.Model` Metadata Artifact.
- `auto`: tries native and falls back safely when the framework is unsupported.
- `none`: logs parameters and metrics but not the trained model.

Registry receives stable model ID, URI, framework, serializer, and artifact
lineage automatically.

Native logging does not guarantee that every future framework version has a
matching Vertex prediction container. The shipped sklearn smoke test is pinned
to `scikit-learn==1.6.1`, `numpy==1.26.4`, and `scipy==1.15.2`, matching the
compatible NumPy 1.x/sklearn 1.6 serving runtime and avoiding conflicts when
TensorFlow 2.19 shares the environment. A project intentionally using a newer
version must provide `serving_image` in its Registry model entry.

## Scale behavior

Each enabled model entry creates one Vertex Experiment. Each candidate/repetition
creates one ExperimentRun. Global and per-model safeguards reject unsafe counts
before training.

## Complete feature validation sequence

Keep `use_tensorboard: false` for every test below. Give every live test a new
`experiment_name` so its expected run count is easy to verify. Run one test at a
time with:

```bash
python -m mlops.experiments.experiment_driver
```

### 1. Grid, native model logging, metrics, and champion selection

The shipped sklearn configuration is this test. Enable only `sklearn_model`, use
`run_count: 2`, `model_logging: native`, `selection_metric:
validation_rmse`, and `metric_goal: minimize`. Expected: two complete runs, two
native models, one champion, one challenger, and a champion manifest.

### 2. One fixed candidate (`single`)

Apply this under the sklearn model's `optional` block:

```yaml
run_count: 1
integration_changes:
  preparation:
    strategy: single
    candidate:
      alpha: 1.0
    iterations_mode: strict
```

Expected: exactly one complete run.

### 3. Exact candidate records (`records`)

```yaml
run_count: 2
integration_changes:
  preparation:
    strategy: records
    records:
      - {alpha: 0.25}
      - {alpha: 2.0}
    iterations_mode: strict
```

Expected: two runs with exactly those alpha values and no Cartesian product.

### 4. DS callable candidate preparation (`callable`)

The sample DS package contains `prepare_candidates`; no Experiments Python code
knows what `alpha` means.

```yaml
run_count: 2
integration_changes:
  preparation:
    strategy: callable
    callable: src.data_science_models.sklearn_regression.training:prepare_candidates
    arguments:
      model_config: $model_config
    iterations_mode: strict
```

Expected: two runs prepared from the DS model configuration.

### 5. Repeated iterations, including 100 runs

Use five runs first as the inexpensive functional test:

```yaml
run_count: 5
integration_changes:
  preparation:
    iterations_mode: repeat
```

Expected: the two configured alpha candidates cycle until five unique run names
are produced. After that succeeds, change only `run_count: 100` to test 100
iterations. `iteration` must remain in `run_name_fields`. The run is rejected
before training if it exceeds `max_runs_per_experiment` or `max_total_runs`.

### 6. Limit a larger candidate list

```yaml
run_count: 2
training_changes:
  training:
    alpha_candidates: [0.01, 0.1, 1.0, 10.0]
integration_changes:
  preparation:
    iterations_mode: limit
```

Expected: only the first two candidates run.

### 7. Repeat every candidate

```yaml
run_count: 4
integration_changes:
  preparation:
    repeat_each: 2
    iterations_mode: strict
```

Expected: both alpha candidates run twice. Run names stay unique because they
contain `iteration`.

### 8. Logging modes

Run these as separate new Experiments:

- `model_logging: native`: sklearn creates an ExperimentModel.
- `model_logging: artifact`: sklearn is serialized and associated as a
  `system.Model` Metadata Artifact.
- `model_logging: auto`: native is attempted first; a compatible sklearn object
  stays native.
- `model_logging: none`: parameters, metrics, selection, and run state are logged
  but no model is logged.
- LightGBM with `model_logging: artifact`: verifies the unsupported-framework
  metadata-artifact path without needing a serving container. The serving image
  is required later only when importing that artifact into Model Registry.

### 9. Maximize selection and selection-only rerun

For sklearn use `selection_metric: validation_r2` and `metric_goal: maximize`.
Expected: the highest R2 run becomes champion. Then perform selection again
without retraining:

```bash
python -m mlops.experiments.experiment_driver --only sklearn_model --select-only
```

Expected: no new ExperimentRuns and the existing runs are ranked again.

### 10. Multiple models in one suite

Enable both shipped model entries with two runs each. Expected: two independent
Vertex Experiments, four total runs, native sklearn logging, artifact LightGBM
logging, and an independent champion in each Experiment.

### 11. Continue after a failed run

Use a new test Experiment, set `stop_on_run_error: false`, use `records`, and
provide one invalid Ridge alpha followed by one valid value:

```yaml
run_count: 2
integration_changes:
  preparation:
    strategy: records
    records:
      - {alpha: -1.0}
      - {alpha: 1.0}
    iterations_mode: strict
```

Expected: the invalid run is marked `FAILED`, the valid run completes, and the
suite returns partial failure. Restore `stop_on_run_error: true` afterward.

### 12. Safeguard rejection without a large cloud run

Set `max_total_runs: 1` while the enabled model requests two runs. Expected: the
driver rejects the plan when the prepared count exceeds the limit. Separately,
set `src/experiment_adapters/config.yaml` `max_runs_per_experiment: 1` and request
two runs; expected: candidate preparation is rejected. Restore both limits after
the tests.

### 13. Disabled flags and TensorBoard opt-out

- `experiments.enabled: false`: the driver exits successfully without creating
  an Experiment.
- One model `enabled: false`: that model alone is skipped.
- `use_tensorboard: false`: Experiment initialization explicitly passes false;
  no hosted TensorBoard is created or linked.

### Automated regression suite

Run this before and after live-cloud tests:

```bash
python -m pytest -q
```

The suite covers configuration merging and validation, all four preparation
strategies, strict/limit/repeat behavior, scale limits, run lifecycle and failed
states, native/artifact model logging, extra artifacts, classification and
time-series logging contracts, naming, ranking, TensorBoard opt-out, and driver
failure-continuation behavior without creating cloud resources.

## Ownership

```text
mlops/experiments/                  Vertex behavior
src/experiment_adapters/            DS-to-platform connection
src/data_science_models/<model>/    DS training code and values
```

Adding a model should require YAML plus DS-owned training code only. The optional
Workbench file is an integration check; both Experiments and Registry run through
their own independent drivers.
