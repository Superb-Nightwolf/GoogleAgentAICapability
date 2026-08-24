"""Credential-safe Vertex initialization using Application Default Credentials."""

from __future__ import annotations

from typing import Any


def initialize_vertex(backend: Any, vertex_config: dict[str, Any]) -> None:
    """Initialize the backend without accepting or logging credential secrets.

    Args:
        backend: Registry backend implementing ``initialize``.
        vertex_config: Project, location, and optional staging bucket.
    """

    backend.initialize(vertex_config)
