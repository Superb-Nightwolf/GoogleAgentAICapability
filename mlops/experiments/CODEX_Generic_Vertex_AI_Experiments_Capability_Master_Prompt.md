# CODEX Generic Vertex AI Experiments Capability — DS-First Master Prompt

Canonical file:
`mlops/experiments/CODEX_Generic_Vertex_AI_Experiments_Capability_Master_Prompt.md`

## Goal

Build a generic Vertex AI Experiments capability whose public YAML is designed
for data scientists, not platform operators. A common model must be connectable by
providing a training function, model config, run count, metric, and logging choice.
Stable SDK/platform settings belong in Python defaults and validators.

## Ownership rules

- `mlops/experiments` owns Vertex lifecycle, logging, comparison, lineage, safety,
  and errors.
- `src/experiment_adapters` connects arbitrary DS functions declaratively.
- `src/data_science_models/<model>` owns data and training.
- Never add use-case/framework branching to generic MLOps Python.
- Use one generic adapter; add models through DS code plus YAML.
- Experiments and Registry independently execute through their drivers.
- The optional Workbench check calls drivers symmetrically.
- Use `config.py`, never `schema.py`, in capability config folders.

## DS-facing Experiments YAML

Keep the shipped YAML small:

```yaml
experiments:
  enabled: true
  mandatory:
    project_id: ${VERTEX_PROJECT_ID:-p-636-np-udp-adt-ds-operations}
    staging_bucket: ${VERTEX_STAGING_BUCKET:-gs://gcp-gcs-636-np-udp-adt-ds-operations-staging-bucket}
  optional:
    location: us-central1
    use_tensorboard: false
    environment: dev
    stop_on_error: true
    stop_on_run_error: true
    max_models: 1000
    max_total_runs: 100000
    artifact_location: ${EXPERIMENT_ARTIFACT_ROOT:-gs://gcp-gcs-636-np-udp-adt-ds-operations-staging-bucket/mlops/experiments}
    write_model_outputs: true
    log_level: INFO
    run_id: null
  models:
    model_key:
      enabled: true
      mandatory:
        experiment_name: logical-name
        integration: integration_key
        framework: sklearn
        selection_metric: validation_rmse
      optional:
        run_count: 2
        metric_goal: minimize
        model_logging: native
        run_name_fields: [use_case, model_family, iteration]
        training_changes: {}
        integration_changes: {}
```

Do not expose TensorBoard resource names, Metadata schema names, stage parameter
keys, serializer fallback logic, refresh timings, or SDK upload arguments in the
normal DS YAML. Expose the simple `use_tensorboard` boolean and default it to
`false`; pass `experiment_tensorboard=False` explicitly because omitted/`None`
causes the Vertex SDK to create or link its default hosted TensorBoard. The
loader expands friendly keys into validated internal settings.

## DS-facing adapter YAML

```yaml
experiment_adapters:
  enabled: true
  mandatory:
    version: 1
  optional:
    max_runs_per_experiment: 10000
  integrations:
    model_key:
      enabled: true
      mandatory:
        model_config: src/data_science_models/model/config.yaml
        training_function: package.module:train_candidate
        framework: sklearn
      optional:
        model_flavor: sklearn-estimator
        model_family: regression
        candidate_strategy: grid
        run_count_rule: strict
        candidate_values:
          alpha: training.alpha_candidates
        output_fields:
          model: estimator
          parameters: training_parameters
          metrics: evaluation_metrics
          framework: framework_name
```

The normal training signature is
`train_candidate(candidate, model_config, write_outputs)`. Support advanced
positional/keyword bindings internally without requiring common users to see them.

## DS model YAML

```yaml
data_science_model:
  enabled: true
  mandatory:
    dataset: {}
    training: {}
  optional:
    dataset: {}
    training: {}
    outputs: {}
```

MLOps must not interpret algorithm-specific keys.

## Required runtime behavior

- Expand component-local mandatory/optional settings without top-level split
  blocks.
- Substitute `${NAME}` and `${NAME:-fallback}`.
- Support single, grid, records, and advanced callable candidate strategies.
- Keep callable preparation in the DS package; the sample sklearn package
  exposes a DS-owned `prepare_candidates` function while Experiments only
  invokes its configured import path.
- Support strict, limit, and repeat run-count behavior.
- Support 100 repeated executions with unique run names.
- Enforce per-model and total-run safeguards before training.
- Map arbitrary DS output to generic params, metrics, model, framework, optional
  metric payloads, artifacts, and metadata.
- Always close failed ExperimentRuns as FAILED.
- Never create or link hosted TensorBoard unless `use_tensorboard: true`.
- Rank completed runs using minimize/maximize and mark champion deterministically.

## Model logging

- `native`: high-level supported ExperimentModel logging.
- `artifact`: serialize and associate `system.Model` with the ExperimentRun.
- `auto`: native then only compatibility-safe artifact fallback.
- `none`: skip model while retaining params/metrics.

Persist stable Registry handoff ID, URI, framework/version, serializer, payload,
and artifact resource. Registry retrieves supported models with
`get_experiment_models()` and unsupported models with `get_artifacts()` plus exact
artifact ID matching.

Pin shipped native-model dependencies to a framework version supported by the
current Vertex prebuilt prediction-container matrix. Do not encode that changing
matrix in generic Python; Registry must accept a `serving_image` override for
newer framework versions.

Pin transitive binary dependencies that affect serialized-model compatibility
when the shipped example relies on a prebuilt container. The sklearn 1.6 example
uses NumPy 1.26.4 and SciPy 1.15.2 so NumPy 2.x is not accidentally introduced
by pip and a TensorFlow 2.19 environment remains valid.

## Documentation rule

Keep `experiments.md` inside the module and write it for DS users: fastest start,
plain-language keys, expected training signature/output, run strategies, repeated
runs, logging choices, scale, ownership, and a sequential live/credential-free
feature-validation matrix. Keep each YAML comment short and actionable. Do not
force a user to understand Vertex SDK internals.

Every implementation iteration must update together:

- all affected YAML comments;
- `experiments.md`;
- this prompt;
- Model Registry docs/prompt when handoff changes;
- tests.

## Acceptance tests

Test component switches, friendly-key normalization, environment substitution,
shipped config preflight, multiple models/runs, every candidate/run-count mode,
100 repetitions, safeguards, output mapping, native/artifact/auto logging,
champion selection, failure lifecycle, Registry handoff, and Workbench driver
symmetry using credential-free backends. Document separate live smoke tests for
single/grid/records/callable, repeat/limit/repeat_each, all four model-logging
modes, minimize/maximize selection, selection-only execution, multi-model suites,
failure continuation, safeguards, disabled switches, and TensorBoard opt-out.

Completion requires Python compilation, parsing all five configs, all tests
passing, no retired root blocks, no `schema.py`, no live resource creation, and
prompts/docs matching the actual filenames and DS-facing schema.
