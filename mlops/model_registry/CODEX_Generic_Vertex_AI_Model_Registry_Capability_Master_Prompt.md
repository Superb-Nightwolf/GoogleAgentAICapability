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
- Native ExperimentModels accept an explicit `serving_image` override when their
  framework version is outside Vertex's prebuilt-container matrix.
- Shipped native smoke-test dependencies include compatible transitive binary
  versions; sklearn 1.6 uses NumPy 1.26.4 and SciPy 1.15.2 instead of versions
  that force an incompatible NumPy 2.x runtime.
- Unsupported Experiment models reuse their exact associated `system.Model` URI.
- Ship a buildable LightGBM custom prediction container under the Registry
  module for the unsupported-artifact sample. It must use the same Python and
  serialized-model dependency versions as training, run without root, load
  `AIP_STORAGE_URI`, and expose Vertex health/predict routes.
- Keep the validated LightGBM serving image as the YAML fallback so DS users do
  not need to export an environment variable. Preserve
  `LIGHTGBM_SERVING_IMAGE_URI` only as an optional override. The current default
  is `us-docker.pkg.dev/gcp-prj-images/gcp-gar-repo-dscoe/mlops-coe/mlops/adt/mlops-vertex-ai-custom-prediction:20260825-051134`.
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
    project_id: ${VERTEX_PROJECT_ID:-p-636-np-udp-adt-ds-operations}
    staging_bucket: ${VERTEX_STAGING_BUCKET:-gs://gcp-gcs-636-np-udp-adt-ds-operations-staging-bucket}
  optional:
    location: us-central1
    artifact_location: ${MODEL_REGISTRY_ARTIFACT_ROOT:-gs://gcp-gcs-636-np-udp-adt-ds-operations-staging-bucket/mlops/registry}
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
            serving_image: ${SKLEARN_SERVING_IMAGE_URI:-us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-6:latest}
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
            artifact_uri: ${EXTERNAL_MODEL_ARTIFACT_URI:-gs://gcp-gcs-636-np-udp-adt-ds-operations-staging-bucket/mlops/registry/external-model/model.pkl}
          optional:
            serving_image: ${EXTERNAL_MODEL_SERVING_IMAGE_URI:-us-docker.pkg.dev/gcp-prj-images/gcp-gar-repo-dscoe/mlops-coe/mlops/adt/mlops-vertex-ai-custom-prediction:20260825-051134}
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

Normalize live run state through `ExperimentRun.get_state()` with a defensive
enum-name fallback, not `str(ExperimentRun.state)`, so completed/champion
selection works across Vertex SDK enum representations.

Permit an explicit official prebuilt image for native ExperimentModels. This
must bypass SDK automatic container matching when a supported patch version
such as sklearn `1.6.1` is compared against a catalog family label such as
`1.6`; it is not a custom-image artifact-upload route.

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
3. register the single resolved ExperimentModel directly, passing an explicitly
   configured serving image when present;
4. never reserialize or re-upload it.

Unsupported Experiment route:

1. retrieve `get_artifacts()`;
2. filter `system.Model`;
3. match persisted artifact ID;
4. reuse artifact URI;
5. require configured serving image;
6. upload as Registry version.

For the shipped LightGBM route, pin training and serving to the same LightGBM,
NumPy, SciPy, sklearn, cloudpickle, and joblib versions. Include Flask, gunicorn,
Google Cloud Storage, Linux OpenMP, a Dockerfile, and exact Artifact Registry /
Cloud Build instructions in `model_registry.md`. Never substitute an sklearn or
XGBoost image for a LightGBM artifact merely to make registration pass.
The executable YAML and documentation must contain the validated serving-image
fallback; an environment export may override it but must never be required.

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
routes, LightGBM container build/push/configuration, safety, and the driver
command.

Update YAML, guide, this prompt, affected Experiments documentation, and tests in
the same change. Tests must cover friendly normalization, approach switches,
configured/names/all/filter discovery, 10,000 names, run selection, safeguards,
resume/idempotency, native direct registration, exact unsupported Artifact reuse,
external lineage, and driver symmetry.

Completion requires all five YAML files to stay DS-readable, every displayed key
to have a short plain-language comment, Python/YAML validation, all tests passing,
and no live GCP resources during credential-free verification.
