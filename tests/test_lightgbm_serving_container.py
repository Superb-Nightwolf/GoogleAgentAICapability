"""Credential-free checks for the shipped LightGBM prediction container."""

from __future__ import annotations

import ast
from pathlib import Path


CONTAINER_ROOT = Path("mlops/model_registry/containers/lightgbm")


def test_lightgbm_container_files_are_buildable_and_pinned() -> None:
    dockerfile = (CONTAINER_ROOT / "Dockerfile").read_text(encoding="utf-8")
    requirements = (CONTAINER_ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim-bookworm" in dockerfile
    assert "libgomp1" in dockerfile
    assert "USER 10001" in dockerfile
    assert "gunicorn" in dockerfile
    for dependency in (
        "cloudpickle==3.1.1",
        "Flask==3.1.2",
        "google-cloud-storage==2.18.2",
        "gunicorn==23.0.0",
        "joblib==1.5.3",
        "lightgbm==4.7.0",
        "numpy==1.26.4",
        "scikit-learn==1.6.1",
        "scipy==1.15.2",
    ):
        assert dependency in requirements


def test_lightgbm_server_is_valid_python_and_implements_vertex_contract() -> None:
    source = (CONTAINER_ROOT / "server.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert "AIP_STORAGE_URI" in source
    assert "AIP_HEALTH_ROUTE" in source
    assert "AIP_PREDICT_ROUTE" in source
    assert '"instances"' in source
    assert '"predictions"' in source
