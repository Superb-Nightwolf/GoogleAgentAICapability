# Vertex AI Model Registry — Data Scientist Guide

## Choose where the model comes from

The two important switches are together:

```yaml
approaches:
  model_from_experiments:
    enabled: true
  model_from_external:
    enabled: false
```

- Experiment models are already logged by Vertex Experiments.
- External models are trained files/objects that have no ExperimentRun.
- Registry never trains a model.

No environment exports are required for the shipped environment. The default
project is `p-636-np-udp-adt-ds-operations`, the staging bucket is
`gs://gcp-gcs-636-np-udp-adt-ds-operations-staging-bucket`, and Registry staging
artifacts are written below `mlops/registry` in that bucket. Environment
variables in `config/config.yaml` remain optional overrides.

## Register known Experiments

Use `discovery_mode: configured`, then list the Experiments:

```yaml
model_from_experiments:
  enabled: true
  optional:
    discovery_mode: configured
    register_runs: champion
  models:
    my_model:
      enabled: true
      mandatory:
        experiment_name: my-model-experiment
      optional:
        registry_model_name: my-model
        framework: sklearn
        serving_image: us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-6:latest
        aliases: [candidate]
```

## Register many Experiments

Change one setting; no Python or thousands of copied model blocks are needed:

```yaml
optional:
  discovery_mode: all
  include_names: '^project-'
  exclude_names: '-archive$'
  register_runs: all_complete
```

Discovery modes:

- `configured`: only model entries in the YAML.
- `names`: exact `experiment_names` list.
- `all`: every visible Vertex Experiment.
- `filter`: Vertex server-side `vertex_filter`.

Run choices:

- `champion`: the best run marked by Experiments.
- `all_complete`: every completed run becomes a Registry version.
- `specific`: one configured `run_name`.

Completed-run filtering uses the SDK's stable `ExperimentRun.get_state()` text
contract. The enum-valued `ExperimentRun.state` property can render numerically
in some SDK versions and must not hide valid champion runs.

The generated default identity uses the Experiment name as the Registry model
name. Each selected run becomes a version under that model.

Examples:

- 1,000 Experiments × 10 completed runs = 1,000 models and 10,000 versions.
- 10,000 Experiments × 10 completed runs = 10,000 models and 100,000 versions.
- Champion mode normally creates one version per Experiment.

## Register an external model

Enable the external approach and fill in the model entry:

```yaml
model_from_external:
  enabled: true
  models:
    external_model:
      enabled: true
      mandatory:
        registry_model_name: my-model
        source_id: my-model-v1
        framework: custom
        input_type: artifact_uri
        artifact_uri: ${EXTERNAL_MODEL_ARTIFACT_URI:-gs://gcp-gcs-636-np-udp-adt-ds-operations-staging-bucket/mlops/registry/external-model/model.pkl}
      optional:
        serving_image: ${EXTERNAL_MODEL_SERVING_IMAGE_URI:-us-docker.pkg.dev/gcp-prj-images/gcp-gar-repo-dscoe/mlops-coe/mlops/adt/mlops-vertex-ai-custom-prediction:20260825-051134}
```

Input types:

- `artifact_uri`: trained model already in GCS.
- `local_path`: already-trained local file.
- `python_loader`: configured function returns an already-trained object.

Change `source_id` whenever the model file changes. This creates a new version;
reusing the same ID safely skips a duplicate.

## Build the LightGBM serving container

Vertex's published prebuilt prediction images do not include LightGBM. The
repository therefore contains a Python 3.12 custom prediction container at
`mlops/model_registry/containers/lightgbm/`. It loads the exact `model.pkl`
written by Experiments, supports `cloudpickle`, `pickle`, and `joblib`, downloads
artifacts from `AIP_STORAGE_URI`, and implements Vertex `/health` and `/predict`
routes.

Runtime libraries are pinned in the container-local `requirements.txt`:

- `lightgbm==4.7.0`
- `numpy==1.26.4`
- `scipy==1.15.2`
- `scikit-learn==1.6.1`
- `cloudpickle==3.1.1`
- `joblib==1.5.3`
- `Flask==3.1.2`
- `gunicorn==23.0.0`
- `google-cloud-storage==2.18.2`
- Debian `libgomp1` for LightGBM/OpenMP and `ca-certificates` for TLS

First confirm that the training environment uses the same LightGBM version:

```bash
python -c "import lightgbm; print(lightgbm.__version__)"
```

If an already-logged run reports another `model.framework_version`, change the
container's LightGBM pin to that exact version before building. A serialized
model should not be served with an assumed framework version.

The shipped Registry config already uses this validated image by default, so no
environment-variable export is required:

```text
us-docker.pkg.dev/gcp-prj-images/gcp-gar-repo-dscoe/mlops-coe/mlops/adt/mlops-vertex-ai-custom-prediction:20260825-051134
```

Use the following only when building a replacement image. Replace the repository
name if your project uses another Artifact Registry Docker repository:

```bash
export PROJECT_ID="$(gcloud config get-value project)"
export REGION="us-central1"
export REPOSITORY="ml-serving"
export IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPOSITORY}/lightgbm-serving:4-7-0"

gcloud services enable artifactregistry.googleapis.com cloudbuild.googleapis.com
gcloud artifacts repositories describe "${REPOSITORY}" --location "${REGION}" || \
  gcloud artifacts repositories create "${REPOSITORY}" \
    --repository-format docker \
    --location "${REGION}" \
    --description "Vertex custom prediction images"

gcloud builds submit mlops/model_registry/containers/lightgbm \
  --tag "${IMAGE_URI}"
```

To test a replacement without editing YAML, optionally run
`export LIGHTGBM_SERVING_IMAGE_URI="${IMAGE_URI}"`. Otherwise, do not export
anything; the committed default is used.

Then enable only the LightGBM Registry entry:

```yaml
model_from_experiments:
  enabled: true
  optional:
    discovery_mode: configured
    register_runs: champion
    max_runs: 1
  models:
    sklearn_model:
      enabled: false
    lightgbm_model:
      enabled: true
      mandatory:
        experiment_name: generic-regression-lightgbm
      optional:
        registry_model_name: generic-regression-lightgbm
        framework: lightgbm
        serving_image: ${LIGHTGBM_SERVING_IMAGE_URI:-us-docker.pkg.dev/gcp-prj-images/gcp-gar-repo-dscoe/mlops-coe/mlops/adt/mlops-vertex-ai-custom-prediction:20260825-051134}
        aliases: [candidate, lightgbm]
```

Register it with the normal component driver:

```bash
python -m mlops.model_registry.model_registry_driver
```

## Supported and unsupported models

- Supported Experiment models use their native `ExperimentModel` and register
  directly without another upload.
- Unsupported Experiment models reuse the exact associated `system.Model`
  artifact created by Experiments.
- External models create standalone lineage metadata before upload.
- `serving_image` is required only when Vertex cannot provide a native serving
  route for the framework.
- `serving_image` may also override the container for a native ExperimentModel
  when its framework version is newer than Vertex's prebuilt container matrix.

The shipped sklearn smoke test uses `scikit-learn==1.6.1`, `numpy==1.26.4`, and
`scipy==1.15.2` so its native ExperimentModel matches the compatible NumPy
1.x/sklearn 1.6 prediction runtime. Changing the training framework version
requires checking the current Vertex container matrix or configuring a
compatible custom `serving_image`.

The sklearn entry explicitly supplies Vertex's official
`sklearn-cpu.1-6:latest` image. This avoids an SDK auto-matching edge case where
the patch version `1.6.1` is compared as newer than the container catalog label
`1.6`. It is still the native ExperimentModel route and does not require a
project-built custom image.

The LightGBM training package and custom prediction image are both pinned to
`lightgbm==4.7.0`. Rebuild the image whenever this training version changes.

## Settings DS users may change

- `project_id`, `staging_bucket`, `location`: Google Cloud destination. Project
  and bucket have ready-to-run defaults in the shipped YAML.
- `artifact_location`: staging location for external/local models. The default is
  `gs://gcp-gcs-636-np-udp-adt-ds-operations-staging-bucket/mlops/registry`.
- `stop_on_error`: continue or stop after a Registry error.
- `max_experiments`: Experiment discovery safety limit.
- `max_runs_per_experiment`: selected runs safety limit.
- `max_total_registrations`: overall model-version safety limit.
- `batch_size`: Experiment definitions handled together.
- `retry_attempts`: retries for temporary Vertex errors.
- `registry_model_name`: stable parent model name.
- `aliases`: friendly labels on the registered version.
- `serving_image`: custom container for unsupported artifacts or a native model
  whose framework version is not covered by a Vertex prebuilt container.

Version hashing, duplicate detection, Metadata schemas, SDK routes, upload
arguments, container health/predict defaults, retry delay, and post-action
defaults are applied automatically and are intentionally hidden from the DS YAML.

## Safety and resume behavior

Discovery is sorted and deduplicated. Configured Experiments are excluded from
discovered duplicates. Registrations run in bounded batches. Transient Vertex
errors retry automatically. Deterministic source aliases mean an interrupted
large job can be rerun; completed versions are skipped.

## Run

```bash
python -m mlops.model_registry.model_registry_driver
```

The driver reads YAML only. It has no model ID, source, alias, or serving-image
arguments. The optional Workbench integration check runs Experiments first and
then Registry through their component drivers.
