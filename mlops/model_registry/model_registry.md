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
        artifact_uri: gs://bucket/model.pkl
      optional:
        serving_image: us-docker.pkg.dev/project/repo/image:tag
```

Input types:

- `artifact_uri`: trained model already in GCS.
- `local_path`: already-trained local file.
- `python_loader`: configured function returns an already-trained object.

Change `source_id` whenever the model file changes. This creates a new version;
reusing the same ID safely skips a duplicate.

## Supported and unsupported models

- Supported Experiment models use their native `ExperimentModel` and register
  directly without another upload.
- Unsupported Experiment models reuse the exact associated `system.Model`
  artifact created by Experiments.
- External models create standalone lineage metadata before upload.
- `serving_image` is required only when Vertex cannot provide a native serving
  route for the framework.

## Settings DS users may change

- `project_id`, `staging_bucket`, `location`: Google Cloud destination.
- `artifact_location`: staging location for external/local models.
- `stop_on_error`: continue or stop after a Registry error.
- `max_experiments`: Experiment discovery safety limit.
- `max_runs_per_experiment`: selected runs safety limit.
- `max_total_registrations`: overall model-version safety limit.
- `batch_size`: Experiment definitions handled together.
- `retry_attempts`: retries for temporary Vertex errors.
- `registry_model_name`: stable parent model name.
- `aliases`: friendly labels on the registered version.
- `serving_image`: custom container for unsupported artifacts.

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
