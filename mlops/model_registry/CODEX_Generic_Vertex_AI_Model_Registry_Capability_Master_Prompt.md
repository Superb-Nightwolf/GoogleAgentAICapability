# CODEX Generic Vertex AI Model Registry Capability — DS-First Master Prompt

Canonical file:
`mlops/model_registry/CODEX_Generic_Vertex_AI_Model_Registry_Capability_Master_Prompt.md`

## Goal

Build a config-only Registry capability for data scientists. Users choose an
Experiment or external approach, model names, selected runs, aliases, and an
optional serving image. Hide stable SDK, lineage, versioning, container-route,
retry-delay, and Metadata defaults in Python normalizers.

## Hard rules

- Registry never trains a model.
- Supported ExperimentModels register directly without duplicate upload.
- Unsupported Experiment models reuse their exact associated `system.Model` URI.
- External models create standalone lineage metadata when enabled.
- Source approaches have obvious colocated switches.
- No runtime model/source/alias/image CLI arguments; YAML owns choices.
- Use high-level `google.cloud.aiplatform` APIs.
- Components execute independently through symmetric drivers.
- Use `config.py`, not `schema.py`.
- Keep module guide and master prompt inside `mlops/model_registry`.

## DS-facing Registry YAML

```yaml
model_registry:
  enabled: true
  mandatory:
    project_id: ${VERTEX_PROJECT_ID:-replace-with-project-id}
    staging_bucket: ${VERTEX_STAGING_BUCKET:-gs://replace-with-staging-bucket}
  optional:
    location: us-central1
    artifact_location: ./registry-artifacts
    stop_on_error: true
    max_experiments: 10000
    max_runs_per_experiment: 1000
    max_total_registrations: 100000
    batch_size: 100
    retry_attempts: 5
    log_level: INFO
  approaches:
    model_from_experiments:
      enabled: true
      mandatory: {}
      optional:
        discovery_mode: configured
        experiment_names: []
        vertex_filter: null
        include_names: null
        exclude_names: null
        register_runs: champion
        max_runs: null
        allow_no_experiments: false
      models:
        model_key:
          enabled: true
          mandatory:
            experiment_name: logical-experiment
          optional:
            registry_model_name: logical-model
            framework: sklearn
            serving_image: null
            aliases: [candidate]
    model_from_external:
      enabled: false
      mandatory: {}
      optional: {}
      models:
        model_key:
          enabled: true
          mandatory:
            registry_model_name: external-model
            source_id: external-model-v1
            framework: custom
            input_type: artifact_uri
            artifact_uri: gs://bucket/model.pkl
          optional:
            serving_image: null
            aliases: [candidate]
```

Do not expose internal `registry_defaults`, raw `source.type`, identity templates,
Metadata artifact schemas, native-model ambiguity policies, container health and
predict routes, serializer settings, hash prefixes, post-actions, or retry timing
in the normal DS config. Expand them into internal validated workflows.

## Friendly option contracts

Discovery modes:

- `configured`: explicit models only;
- `names`: exact `experiment_names`;
- `all`: every visible Experiment through high-level `Experiment.list()`;
- `filter`: high-level server filter in `vertex_filter`.

Run choices:

- `champion`: unique marked champion;
- `all_complete`: every completed run;
- `specific`: exact `run_name`.

External input types:

- `artifact_uri` with `artifact_uri`;
- `local_path` with `local_path`;
- `python_loader` with module, function, and arguments.

## Scale requirements

- Support 10,000 discovered Experiments from YAML alone.
- Inject Experiment name into generic identity so one Experiment maps to one
  logical Registry model by default.
- Each selected run maps to a version.
- 10,000 Experiments × 10 runs maps to 10,000 models and 100,000 versions.
- Deduplicate and sort discovery; exclude explicitly configured duplicates.
- Enforce Experiment, per-Experiment-run, and total-registration safeguards.
- Process bounded batches.
- Retry only recognized transient service/quota errors.
- Deterministic source aliases make interrupted execution resumable.

## Source routes

Supported Experiment route:

1. list selected runs;
2. retrieve `get_experiment_models()`;
3. register the single resolved ExperimentModel directly;
4. never reserialize or re-upload it.

Unsupported Experiment route:

1. retrieve `get_artifacts()`;
2. filter `system.Model`;
3. match persisted artifact ID;
4. reuse artifact URI;
5. require configured serving image;
6. upload as Registry version.

External route:

1. resolve existing URI/local file/loader result;
2. stage only when necessary;
3. create/reuse standalone lineage Artifact;
4. upload/register using deterministic source ID.

## Hidden internal defaults

Normalizers must generate validated defaults for:

- version mode `auto`, default version, friendly and source aliases;
- per-logical-model idempotency lookup;
- source/framework/version/URI lookup keys;
- exact Metadata Artifact matching;
- supported native framework list;
- serializer and upload synchronization;
- custom container routes/ports;
- metadata labels/properties;
- disabled evaluation/update/copy/management actions;
- retry backoff and structured results.

These capabilities may remain available through Python/internal advanced overrides,
but must not clutter shipped DS YAML.

## Driver and failures

Run independently with:

```bash
python -m mlops.model_registry.model_registry_driver
```

Validate friendly config before Vertex initialization. Report contextual errors
for invalid discovery/run/input choices, missing values, unsafe fan-out, ambiguous
models/artifacts, unsupported serving configuration, identity, and versioning.
Continuation returns PARTIAL_FAILURE; it never hides errors.

## Documentation and tests

`model_registry.md` must be a short DS guide showing approach selection, known and
large-scale Experiments, external models, cardinality, supported/unsupported
routes, safety, and the driver command.

Update YAML, guide, this prompt, affected Experiments documentation, and tests in
the same change. Tests must cover friendly normalization, approach switches,
configured/names/all/filter discovery, 10,000 names, run selection, safeguards,
resume/idempotency, native direct registration, exact unsupported Artifact reuse,
external lineage, and driver symmetry.

Completion requires all five YAML files to stay DS-readable, every displayed key
to have a short plain-language comment, Python/YAML validation, all tests passing,
and no live GCP resources during credential-free verification.
