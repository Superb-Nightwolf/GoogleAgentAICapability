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

## Experiments config in plain language

- `project_id` and `staging_bucket`: where Vertex stores tracking/model data.
- `location`: Vertex region.
- `environment`: text such as dev/test/prod added to run metadata.
- `stop_on_error`: whether the next model should run after one model fails.
- `stop_on_run_error`: whether later candidates should run after one candidate fails.
- `max_models` and `max_total_runs`: protection against accidental large jobs.
- `artifact_location`: where unsupported model files and best-run files go.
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

Stable SDK settings such as retry timing, Metadata schema, TensorBoard arguments,
serializer defaults, stage keys, refresh behavior, and resource naming are not
shown to DS users. They are applied by the normalizer.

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

## Scale behavior

Each enabled model entry creates one Vertex Experiment. Each candidate/repetition
creates one ExperimentRun. Global and per-model safeguards reject unsafe counts
before training.

## Ownership

```text
mlops/experiments/                  Vertex behavior
src/experiment_adapters/            DS-to-platform connection
src/data_science_models/<model>/    DS training code and values
```

Adding a model should require YAML plus DS-owned training code only. The optional
Workbench file is an integration check; both Experiments and Registry run through
their own independent drivers.
