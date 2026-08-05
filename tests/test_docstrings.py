"""Static checks for function-based implementation and function docstrings."""

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "mlops" / "experiments"


def test_capability_has_no_custom_class_declarations():
    """The capability implementation should remain function based."""
    class_nodes = []
    for path in ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        class_nodes.extend(
            (path, node.name)
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef)
        )
    assert class_nodes == []


def test_all_capability_functions_have_docstrings():
    """Every function in the capability package should have a docstring."""
    missing = []
    for path in ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if ast.get_docstring(node) is None:
                    missing.append((path, node.name, node.lineno))
    assert missing == []
