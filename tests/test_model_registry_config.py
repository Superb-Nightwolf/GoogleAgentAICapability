"""Model Registry component/approach hierarchy and environment tests."""

from mlops.model_registry.utils.config_loader import load_config


def test_registry_workflows_merge_by_key_and_substitute_environment(tmp_path) -> None:
    path = tmp_path / "registry.yaml"
    path.write_text(
        """
model_registry:
  enabled: true
  mandatory:
    vertex_ai: {project_id: '${PROJECT}', location: us-central1}
    registry: {artifact_root_uri: './artifacts'}
  optional:
    registry_defaults:
      enabled: false
      versioning: {mode: auto, is_default_version: true, version_aliases: [], idempotency: {enabled: true}}
      upload: {serializer: pickle}
  approaches:
    model_from_external:
      enabled: true
      mandatory: {}
      optional: {defaults: {}}
      models:
        a:
          enabled: true
          mandatory:
            source: {source_id: one, framework: custom, input: {mode: artifact_uri, artifact_uri: 'gs://b/m'}}
            identity: {fields: {kind: {fallback: model}}, model_id_template: '{kind}', display_name_template: '{kind}'}
          optional: {}
""",
        encoding="utf-8",
    )
    config = load_config(path, {"PROJECT": "resolved"})
    assert config["vertex_ai"]["project_id"] == "resolved"
    assert config["registry_models"]["a"]["enabled"] is True
    assert config["registry_models"]["a"]["versioning"]["mode"] == "auto"
